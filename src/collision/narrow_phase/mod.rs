//! Updates and manages contact pairs between colliders.
//!
//! # Overview
//!
//! Before the narrow phase, the [broad phase](super::broad_phase) creates a contact pair
//! in the [`ContactGraph`] resource for each pair of intersecting [`ColliderAabb`]s.
//!
//! The narrow phase then determines which contact pairs found in the [`ContactGraph`] are touching,
//! and computes updated contact points and normals in a parallel loop.
//!
//! Afterwards, the narrow phase removes contact pairs whose AABBs no longer overlap,
//! and writes collision events for colliders that started or stopped touching.
//! This is done in a fast serial loop to preserve determinism.
//!
//! The [solver](dynamics::solver) then generates a [`ContactConstraint`]
//! for each contact pair that is touching or expected to touch during the time step.
//!
//! [`ContactConstraint`]: dynamics::solver::contact::ContactConstraint

mod system_param;
#[cfg(all(test, feature = "3d"))]
mod tests;
use system_param::ContactStatusBits;
#[cfg(feature = "parallel")]
use system_param::NarrowPhaseThreadLocals;
pub use system_param::{ContactStatusChange, ContactStatusChangeQueue, NarrowPhase};

use core::marker::PhantomData;

use crate::{
    collider_tree::{ColliderTreeProxyKey, MovedProxies},
    dynamics::joints::joint_graph::JointGraph,
    prelude::*,
};
use bevy::{
    ecs::{
        entity_disabling::Disabled,
        intern::Interned,
        schedule::ScheduleLabel,
        system::{
            StaticSystemParam, SystemParam, SystemParamItem, SystemState,
            lifetimeless::{SQuery, SResMut},
        },
    },
    prelude::*,
};

use super::{CollisionDiagnostics, contact_types::ContactEdgeFlags};

/// A [narrow phase](crate::collision::narrow_phase) plugin for updating and managing contact pairs
/// between colliders of type `C`.
///
/// See the [module-level documentation](crate::collision::narrow_phase) for more information.
///
/// # Collider Types
///
/// The plugin takes a collider type. This should be [`Collider`] for
/// the vast majority of applications, but for custom collision backends
/// you may use any collider that implements the [`AnyCollider`] trait.
pub struct NarrowPhasePlugin<C: AnyCollider, H: CollisionHooks = ()> {
    schedule: Interned<dyn ScheduleLabel>,
    _phantom: PhantomData<(C, H)>,
}

impl<C: AnyCollider, H: CollisionHooks> NarrowPhasePlugin<C, H> {
    /// Creates a [`NarrowPhasePlugin`] with the schedule used for running its systems.
    ///
    /// The default schedule is [`PhysicsSchedule`].
    pub fn new(schedule: impl ScheduleLabel) -> Self {
        Self {
            schedule: schedule.intern(),
            _phantom: PhantomData,
        }
    }
}

impl<C: AnyCollider, H: CollisionHooks> Default for NarrowPhasePlugin<C, H> {
    fn default() -> Self {
        Self::new(PhysicsSchedule)
    }
}

/// A resource that indicates that the narrow phase has been initialized.
///
/// This is used to ensure that some systems are only added once
/// even with multiple collider types.
#[derive(Resource, Default)]
struct NarrowPhaseInitialized;

impl<C: AnyCollider, H: CollisionHooks + 'static> Plugin for NarrowPhasePlugin<C, H>
where
    for<'w, 's> SystemParamItem<'w, 's, H>: CollisionHooks,
{
    fn build(&self, app: &mut App) {
        let already_initialized = app.world().is_resource_added::<NarrowPhaseInitialized>();

        app.init_resource::<NarrowPhaseConfig>()
            .init_resource::<ContactGraph>()
            .init_resource::<JointGraph>()
            .init_resource::<ContactStatusBits>()
            .init_resource::<ContactStatusChangeQueue>()
            .init_resource::<DefaultFriction>()
            .init_resource::<DefaultRestitution>();

        #[cfg(feature = "parallel")]
        app.init_resource::<NarrowPhaseThreadLocals>();

        app.add_message::<CollisionStart>()
            .add_message::<CollisionEnd>();

        // Set up system set scheduling.
        app.configure_sets(
            self.schedule,
            (
                NarrowPhaseSystems::First,
                NarrowPhaseSystems::Update,
                NarrowPhaseSystems::Last,
            )
                .chain()
                .in_set(PhysicsStepSystems::NarrowPhase),
        );
        app.configure_sets(
            self.schedule,
            CollisionEventSystems.in_set(PhysicsStepSystems::Finalize),
        );

        // Refresh the contacts of a collider whose shape is replaced.
        app.add_observer(refresh_replaced_collider::<C>);

        // Perform narrow phase collision detection.
        app.add_systems(
            self.schedule,
            update_narrow_phase::<C, H>
                .in_set(NarrowPhaseSystems::Update)
                // Allowing ambiguities is required so that it's possible
                // to have multiple collision backends at the same time.
                .ambiguous_with_all(),
        );

        if !already_initialized {
            // Remove collision pairs when colliders are disabled or removed.
            app.add_observer(remove_collider_on::<Add<(Disabled, ColliderDisabled)>>);
            app.add_observer(remove_collider_on::<Remove<ColliderMarker>>);

            // Add colliders to the constraint graph when `Sensor` is removed,
            // and remove them when `Sensor` is added.
            // TODO: If we separate sensors from normal colliders, this won't be needed.
            app.add_observer(on_add_sensor);
            app.add_observer(on_remove_sensor);

            // Add contacts to the constraint graph when a body is enabled,
            // and remove them when a body is disabled.
            app.add_observer(on_body_remove_rigid_body_disabled);
            app.add_observer(on_disable_body);

            // Remove contacts when the body body is disabled or `RigidBody` is replaced or removed.
            app.add_observer(remove_body_on::<Insert<RigidBody>>);
            app.add_observer(remove_body_on::<Remove<RigidBody>>);

            // Remove the contacts a collider made under another body when it comes to ride one.
            app.add_observer(remove_pairs_of_another_body);

            let restart_state = CachedRestartContactsState(SystemState::new(app.world_mut()));
            app.insert_resource(restart_state);

            // Trigger collision events for colliders that started or stopped touching.
            app.add_systems(
                self.schedule,
                trigger_collision_events
                    .in_set(CollisionEventSystems)
                    // TODO: Ideally we don't need to make this ambiguous, but currently it is
                    //       to avoid conflicts since the system has exclusive world access.
                    .ambiguous_with(PhysicsStepSystems::Finalize),
            );
        }

        app.init_resource::<NarrowPhaseInitialized>();
    }

    fn finish(&self, app: &mut App) {
        // Register timer and counter diagnostics for collision detection.
        app.register_physics_diagnostics::<CollisionDiagnostics>();
    }
}

/// A system set for triggering the [`CollisionStart`] and [`CollisionEnd`] events.
///
/// Runs in [`PhysicsStepSystems::Finalize`], after the solver has run and contact impulses
/// have been computed and applied.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CollisionEventSystems;

/// A resource for configuring the [narrow phase](NarrowPhasePlugin).
#[derive(Resource, Reflect, Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serialize", reflect(Serialize, Deserialize))]
#[reflect(Debug, Resource, PartialEq)]
pub struct NarrowPhaseConfig {
    /// A small, positive contact tolerance to help ensure that contacts are not missed
    /// due to numerical issues or solver jitter for objects that are in continuous
    /// contact, such as pushing against each other.
    ///
    /// This is implicitly scaled by the [`PhysicsLengthUnit`].
    ///
    /// Default: `0.02`
    pub contact_tolerance: f32,

    /// The distance at which contact points can be recycled from the previous frame
    /// to the current frame.
    ///
    /// Setting this to zero will disable contact recycling.
    ///
    /// This is implicitly scaled by the [`PhysicsLengthUnit`].
    ///
    /// Default: `0.05`
    pub recycle_distance: f32,

    /// The angle (in radians) between the previous contact normal and the current contact normal
    /// at which contact points can be recycled from the previous frame to the current frame.
    ///
    #[cfg_attr(feature = "2d", doc = "Default: `0.2` (approximately 11.5 degrees)")]
    #[cfg_attr(feature = "3d", doc = "Default: 0.175 (approximately 10 degrees)")]
    pub recycle_angle: f32,

    /// If `true`, the current contacts will be matched with the previous contacts
    /// based on feature IDs or contact positions, and the contact impulses from
    /// the previous frame will be copied over for the new contacts.
    ///
    /// Using these impulses as the initial guess is referred to as *warm starting*,
    /// and it can help the contact solver resolve overlap and stabilize much faster.
    ///
    /// Default: `true`
    pub match_contacts: bool,
}

impl Default for NarrowPhaseConfig {
    fn default() -> Self {
        Self {
            // TODO: Investigate if this could be smaller
            contact_tolerance: 0.02,
            recycle_distance: 0.05,
            // NOTE: These defaults are from Box2D and Box3D
            #[cfg(feature = "2d")]
            recycle_angle: 0.2,
            #[cfg(feature = "3d")]
            recycle_angle: 0.175,
            match_contacts: true,
        }
    }
}

/// System sets for systems running in [`PhysicsStepSystems::NarrowPhase`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NarrowPhaseSystems {
    /// Runs at the start of the narrow phase. Empty by default.
    First,
    /// Updates contacts in the [`ContactGraph`] and processes contact state changes.
    Update,
    /// Runs at the end of the narrow phase. Empty by default.
    Last,
}

/// A deprecated alias for [`NarrowPhaseSystems`].
#[deprecated(since = "0.4.0", note = "Renamed to `NarrowPhaseSystems`")]
pub type NarrowPhaseSet = NarrowPhaseSystems;

fn update_narrow_phase<C: AnyCollider, H: CollisionHooks + 'static>(
    mut narrow_phase: NarrowPhase<C>,
    mut collision_started_writer: MessageWriter<CollisionStart>,
    mut collision_ended_writer: MessageWriter<CollisionEnd>,
    time: Res<Time>,
    hooks: StaticSystemParam<H>,
    context: StaticSystemParam<C::Context>,
    mut commands: ParallelCommands,
    mut diagnostics: ResMut<CollisionDiagnostics>,
) where
    for<'w, 's> SystemParamItem<'w, 's, H>: CollisionHooks,
{
    let start = crate::utils::Instant::now();

    narrow_phase.update::<H>(
        &mut collision_started_writer,
        &mut collision_ended_writer,
        time.delta_secs(),
        &hooks,
        &context,
        &mut diagnostics,
        &mut commands,
    );

    diagnostics.narrow_phase = start.elapsed();
    diagnostics.contact_count = narrow_phase.contact_graph.edges.edge_count() as u32;
}

#[derive(SystemParam)]
struct TriggerCollisionEventsContext<'w, 's> {
    query: Query<'w, 's, Has<CollisionEventsEnabled>>,
    started: MessageReader<'w, 's, CollisionStart>,
    ended: MessageReader<'w, 's, CollisionEnd>,
}

/// Triggers [`CollisionStart`] and [`CollisionEnd`] events for colliders
/// that started or stopped touching and have the [`CollisionEventsEnabled`] component.
fn trigger_collision_events(
    // We use exclusive access here to avoid queuing a new command for each event.
    world: &mut World,
    state: &mut SystemState<TriggerCollisionEventsContext>,
    // Cache pairs in buffers to avoid reallocating every time.
    mut started: Local<Vec<CollisionStart>>,
    mut ended: Local<Vec<CollisionEnd>>,
) {
    let mut state = state.get_mut(world).unwrap();

    // Collect `CollisionStart` events.
    for event in state.started.read() {
        let Ok([events_enabled1, events_enabled2]) =
            state.query.get_many([event.collider1, event.collider2])
        else {
            continue;
        };

        if events_enabled1 {
            started.push(CollisionStart {
                collider1: event.collider1,
                collider2: event.collider2,
                body1: event.body1,
                body2: event.body2,
            });
        }
        if events_enabled2 {
            started.push(CollisionStart {
                collider1: event.collider2,
                collider2: event.collider1,
                body1: event.body2,
                body2: event.body1,
            });
        }
    }

    // Collect `CollisionEnd` events.
    for event in state.ended.read() {
        let Ok([events_enabled1, events_enabled2]) =
            state.query.get_many([event.collider1, event.collider2])
        else {
            continue;
        };

        if events_enabled1 {
            ended.push(CollisionEnd {
                collider1: event.collider1,
                collider2: event.collider2,
                body1: event.body1,
                body2: event.body2,
            });
        }
        if events_enabled2 {
            ended.push(CollisionEnd {
                collider1: event.collider2,
                collider2: event.collider1,
                body1: event.body2,
                body2: event.body1,
            });
        }
    }

    // Trigger the events, draining the buffers in the process.
    started.drain(..).for_each(|event| {
        world.trigger(event);
    });
    ended.drain(..).for_each(|event| {
        world.trigger(event);
    });
}

// ===============================================================
// The rest of this module contains observers and helper functions
// for updating the contact graph when bodies or colliders are
// added/removed or enabled/disabled.
// ===============================================================

// Cases to consider:
// - Collider is removed -> remove all contacts
// - Collider is disabled -> remove all contacts
// - Collider becomes a sensor -> remove all touching contacts from constraint graph and islands
// - Collider stops being a sensor -> add all touching contacts to constraint graph and islands
// - Body is removed -> remove all touching contacts from constraint graph and islands
// - Body is disabled -> remove all touching contacts from constraint graph and islands
// - Body is enabled -> add all touching contacts to constraint graph and islands
// - Body becomes static -> remove all static-static contacts

/// Removes a collider from the [`ContactGraph`].
///
/// Also removes the collider from the [`CollidingEntities`] of the other entity
/// and writes a [`CollisionEnd`] event.
///
/// The constraint graph and island bookkeeping are *not* updated here.
/// Instead, a [`ContactStatusChange`] is recorded for each touching contact.
/// This keeps the narrow phase and solver decoupled.
fn remove_collider(
    entity: Entity,
    contact_graph: &mut ContactGraph,
    contact_status_changes: &mut ContactStatusChangeQueue,
    colliding_entities_query: &mut Query<&mut CollidingEntities, Allow<Disabled>>,
    message_writer: &mut MessageWriter<CollisionEnd>,
) {
    contact_graph.remove_collider_with(entity, |contact_graph, contact_id| {
        // Get the contact edge.
        let contact_edge = contact_graph.edge_weight(contact_id.into()).unwrap();

        // If the contact pair was not touching, we don't need to do anything.
        if !contact_edge.flags.contains(ContactEdgeFlags::TOUCHING) {
            return;
        }

        // Send a collision ended event.
        if contact_edge
            .flags
            .contains(ContactEdgeFlags::CONTACT_EVENTS)
        {
            message_writer.write(CollisionEnd {
                collider1: contact_edge.collider1,
                collider2: contact_edge.collider2,
                body1: contact_edge.body1,
                body2: contact_edge.body2,
            });
        }

        // Remove the entity from the `CollidingEntities` of the other entity.
        let other_entity = if contact_edge.collider1 == entity {
            contact_edge.collider2
        } else {
            contact_edge.collider1
        };
        if let Ok(mut colliding_entities) = colliding_entities_query.get_mut(other_entity) {
            colliding_entities.remove(&entity);
        }

        if let (Some(body1), Some(body2)) = (contact_edge.body1, contact_edge.body2) {
            contact_status_changes.push(ContactStatusChange::StoppedGeneratingConstraints {
                contact_id,
                body1,
                body2,
            });
        }
    });
}

/// Removes contacts from the [`ContactGraph`] when a body is removed.
fn remove_body_on<E: EventPattern<Event: EntityEvent>>(
    trigger: On<E>,
    body_collider_query: Query<&RigidBodyColliders>,
    mut colliding_entities_query: Query<&mut CollidingEntities, Allow<Disabled>>,
    mut message_writer: MessageWriter<CollisionEnd>,
    mut contact_status_changes: ResMut<ContactStatusChangeQueue>,
    mut contact_graph: ResMut<ContactGraph>,
) {
    let Ok(colliders) = body_collider_query.get(trigger.event_target()) else {
        return;
    };

    // TODO: Only remove static-static contacts and unlink from islands.
    for collider in colliders {
        remove_collider(
            collider,
            &mut contact_graph,
            &mut contact_status_changes,
            &mut colliding_entities_query,
            &mut message_writer,
        );
    }
}

/// Removes colliders from the [`ContactGraph`] when the given trigger is activated.
///
/// Also removes the collider from the [`CollidingEntities`] of the other entity,
/// wakes up the other body, and writes a [`CollisionEnd`] event.
fn remove_collider_on<E: EventPattern<Event: EntityEvent>>(
    trigger: On<E>,
    mut contact_graph: ResMut<ContactGraph>,
    mut contact_status_changes: ResMut<ContactStatusChangeQueue>,
    mut query: Query<&mut CollidingEntities, Allow<Disabled>>,
    mut message_writer: MessageWriter<CollisionEnd>,
) {
    let entity = trigger.event_target();

    // Remove the collider from the contact graph.
    remove_collider(
        entity,
        &mut contact_graph,
        &mut contact_status_changes,
        &mut query,
        &mut message_writer,
    );
}

/// Removes the touching contacts of a body from the [`ContactGraph`] when the body
/// is enabled by removing [`RigidBodyDisabled`], so that they are re-created fresh.
fn on_body_remove_rigid_body_disabled(
    trigger: On<Remove<RigidBodyDisabled>>,
    body_collider_query: Query<&RigidBodyColliders>,
    mut contact_status_changes: ResMut<ContactStatusChangeQueue>,
    mut contact_graph: ResMut<ContactGraph>,
    mut colliding_entities_query: Query<&mut CollidingEntities, Allow<Disabled>>,
    mut message_writer: MessageWriter<CollisionEnd>,
) {
    let Ok(colliders) = body_collider_query.get(trigger.entity) else {
        return;
    };

    for collider in colliders {
        remove_collider(
            collider,
            &mut contact_graph,
            &mut contact_status_changes,
            &mut colliding_entities_query,
            &mut message_writer,
        );
    }
}

/// Removes the touching contacts of a body from the [`ContactGraph`]
/// when the body is disabled with [`Disabled`] or [`RigidBodyDisabled`].
fn on_disable_body(
    trigger: On<Add<(Disabled, RigidBodyDisabled)>>,
    body_collider_query: Query<&RigidBodyColliders, Allow<Disabled>>,
    mut contact_status_changes: ResMut<ContactStatusChangeQueue>,
    mut contact_graph: ResMut<ContactGraph>,
    mut colliding_entities_query: Query<&mut CollidingEntities, Allow<Disabled>>,
    mut message_writer: MessageWriter<CollisionEnd>,
) {
    let Ok(colliders) = body_collider_query.get(trigger.entity) else {
        return;
    };

    for collider in colliders {
        remove_collider(
            collider,
            &mut contact_graph,
            &mut contact_status_changes,
            &mut colliding_entities_query,
            &mut message_writer,
        );
    }
}

/// Refreshes the contacts of a collider whose shape was replaced: its pairs
/// skip contact recycling at their next update, so that none reuses the
/// points computed for the shape before, and its body and the bodies it
/// pairs with wake, as a sleeping pair is not updated.
fn refresh_replaced_collider<C: AnyCollider>(
    trigger: On<Insert<C>>,
    collider_query: Query<Option<&ColliderOf>, Without<ColliderDisabled>>,
    sleeping_query: Query<(), With<Sleeping>>,
    mut contact_graph: ResMut<ContactGraph>,
    mut commands: Commands,
) {
    let entity = trigger.entity;
    let Ok(collider_of) = collider_query.get(entity) else {
        return;
    };
    let mut bodies: Vec<Entity> = collider_of.map(|of| of.body).into_iter().collect();
    let mut contact_ids = Vec::new();
    for edge in contact_graph.contact_edges_with(entity) {
        contact_ids.push(edge.id);
        bodies.extend(edge.body1.into_iter().chain(edge.body2));
    }
    for contact_id in contact_ids {
        if let Some((_, contact_pair)) = contact_graph.get_mut_by_id(contact_id) {
            contact_pair.recycling_cache = None;
        }
    }
    bodies.sort_unstable();
    bodies.dedup();
    for body in bodies {
        if sleeping_query.contains(body) {
            commands.queue(move |world: &mut World| {
                let _ = WakeBody(body).apply(world);
            });
        }
    }
}

/// Removes the pairs of a collider that come to ride a body other than the
/// one they store, for the broad phase to make again those that may stand
/// under it: a pair stores its two bodies once, as it is made.
fn remove_pairs_of_another_body(
    trigger: On<Insert<ColliderOf>>,
    collider_query: Query<&ColliderOf>,
    mut contact_graph: ResMut<ContactGraph>,
    mut contact_status_changes: ResMut<ContactStatusChangeQueue>,
    mut colliding_entities_query: Query<&mut CollidingEntities, Allow<Disabled>>,
    mut message_writer: MessageWriter<CollisionEnd>,
) {
    let entity = trigger.entity;
    let Ok(&ColliderOf { body }) = collider_query.get(entity) else {
        return;
    };
    let stale = contact_graph.contact_edges_with(entity).any(|edge| {
        let stored = if edge.collider1 == entity {
            edge.body1
        } else {
            edge.body2
        };
        stored != Some(body)
    });
    if stale {
        remove_collider(
            entity,
            &mut contact_graph,
            &mut contact_status_changes,
            &mut colliding_entities_query,
            &mut message_writer,
        );
    }
}

/// The system state [`RestartContacts`] removes a collider's pairs through.
#[derive(Resource)]
struct CachedRestartContactsState(
    SystemState<(
        SResMut<ContactGraph>,
        SResMut<ContactStatusChangeQueue>,
        SQuery<&'static mut CollidingEntities, Allow<Disabled>>,
        MessageWriter<'static, CollisionEnd>,
        SResMut<MovedProxies>,
        SQuery<&'static ColliderTreeProxyKey>,
    )>,
);

/// A [`Command`] that restarts the contacts of a collider: its pairs are
/// removed at once, with a [`CollisionEnd`] for each touching one, its body
/// wakes, and the broad phase makes them again at the next step, as pairs
/// that start touching anew.
pub struct RestartContacts(pub Entity);

impl Command for RestartContacts {
    type Out = ();
    fn apply(self, world: &mut World) {
        let collider = self.0;
        world.try_resource_scope(|world, mut state: Mut<CachedRestartContactsState>| {
            let (
                mut contact_graph,
                mut contact_status_changes,
                mut colliding_entities_query,
                mut message_writer,
                mut moved_proxies,
                proxy_keys,
            ) = state.0.get_mut(world).unwrap();
            remove_collider(
                collider,
                &mut contact_graph,
                &mut contact_status_changes,
                &mut colliding_entities_query,
                &mut message_writer,
            );
            if let Ok(&proxy_key) = proxy_keys.get(collider)
                && proxy_key != ColliderTreeProxyKey::PLACEHOLDER
            {
                moved_proxies.insert(proxy_key);
            }
        });
        if let Some(&ColliderOf { body }) = world.get::<ColliderOf>(collider)
            && world.get::<Sleeping>(body).is_some()
        {
            let _ = WakeBody(body).apply(world);
        }
    }
}

// TODO: These are currently used just for sensors. It wouldn't be needed if sensor logic
//       was separate from normal colliders and didn't compute contact manifolds.

/// Removes the touching contacts of a collider from the [`ContactGraph`]
/// when a collider becomes a [`Sensor`].
fn on_add_sensor(
    trigger: On<Add<Sensor>>,
    mut contact_status_changes: ResMut<ContactStatusChangeQueue>,
    mut contact_graph: ResMut<ContactGraph>,
    mut colliding_entities_query: Query<&mut CollidingEntities, Allow<Disabled>>,
    mut message_writer: MessageWriter<CollisionEnd>,
) {
    remove_collider(
        trigger.entity,
        &mut contact_graph,
        &mut contact_status_changes,
        &mut colliding_entities_query,
        &mut message_writer,
    );
}

/// Removes the touching contacts of a collider from the [`ContactGraph`]
/// when a collider stops being a [`Sensor`], so that they are re-created fresh.
fn on_remove_sensor(
    trigger: On<Remove<Sensor>>,
    mut contact_status_changes: ResMut<ContactStatusChangeQueue>,
    mut contact_graph: ResMut<ContactGraph>,
    mut colliding_entities_query: Query<&mut CollidingEntities, Allow<Disabled>>,
    mut message_writer: MessageWriter<CollisionEnd>,
) {
    remove_collider(
        trigger.entity,
        &mut contact_graph,
        &mut contact_status_changes,
        &mut colliding_entities_query,
        &mut message_writer,
    );
}
