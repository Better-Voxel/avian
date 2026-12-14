use core::time::Duration;

use bevy::{mesh::MeshPlugin, prelude::*, time::TimeUpdateStrategy};

use crate::prelude::*;

const TIMESTEP: f32 = 1.0 / 64.0;

fn create_app() -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        PhysicsPlugins::default(),
        TransformPlugin,
        #[cfg(feature = "bevy_scene")]
        AssetPlugin::default(),
        #[cfg(feature = "bevy_scene")]
        bevy::scene::ScenePlugin,
        MeshPlugin,
    ));
    app.insert_resource(Time::<Fixed>::from_duration(Duration::from_secs_f32(
        TIMESTEP,
    )));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
        TIMESTEP,
    )));
    app.finish();
    app.cleanup();
    app
}

fn step(app: &mut App, steps: usize) {
    for _ in 0..steps {
        app.update();
    }
}

/// A static floor whose top is at y 0 and a dynamic cube resting on it.
fn floor_and_cube(app: &mut App) -> (Entity, Entity) {
    let floor = app
        .world_mut()
        .spawn((
            RigidBody::Static,
            Collider::cuboid(10.0, 1.0, 10.0),
            Transform::from_xyz(0.0, -0.5, 0.0),
        ))
        .id();
    let cube = app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(1.0, 1.0, 1.0),
            CollisionEventsEnabled,
            Transform::from_xyz(0.0, 0.5, 0.0),
        ))
        .id();
    (floor, cube)
}

/// The bodies whose colliders started touching, in the order they were told.
#[derive(Resource, Default)]
struct Starts(Vec<Entity>);

fn count_starts(app: &mut App) {
    app.init_resource::<Starts>();
    app.add_observer(|event: On<CollisionStart>, mut starts: ResMut<Starts>| {
        starts.0.push(event.collider1);
    });
}

#[test]
fn a_replaced_collider_skips_recycling_and_wakes_the_bodies_it_pairs_with() {
    let mut app = create_app();
    let (floor, cube) = floor_and_cube(&mut app);
    step(&mut app, 20);
    let (_, pair) = app
        .world()
        .resource::<ContactGraph>()
        .get(floor, cube)
        .expect("the cube rests on the floor");
    assert!(pair.recycling_cache.is_some());
    SleepBody(cube).apply(app.world_mut()).unwrap();
    assert!(app.world().get::<Sleeping>(cube).is_some());

    app.world_mut()
        .entity_mut(floor)
        .insert(Collider::cuboid(10.0, 2.0, 10.0));
    app.world_mut().flush();

    let (_, pair) = app
        .world()
        .resource::<ContactGraph>()
        .get(floor, cube)
        .expect("the pair stands");
    assert!(
        pair.recycling_cache.is_none(),
        "the contact is computed again, never recycled from the old shape"
    );
    assert!(
        app.world().get::<Sleeping>(cube).is_none(),
        "the cube resting on the replaced collider wakes"
    );
}

#[test]
fn a_collider_coming_to_ride_another_body_drops_its_pairs_and_pairs_again_under_it() {
    let mut app = create_app();
    let floor = app
        .world_mut()
        .spawn((
            RigidBody::Static,
            Collider::cuboid(10.0, 1.0, 10.0),
            Transform::from_xyz(0.0, -0.5, 0.0),
        ))
        .id();
    // A collider with no body, overlapping the floor.
    let plate = app
        .world_mut()
        .spawn((
            Collider::cuboid(1.0, 0.2, 1.0),
            Transform::from_xyz(0.0, 0.05, 0.0),
        ))
        .id();
    step(&mut app, 2);
    let stored = |app: &App| {
        app.world()
            .resource::<ContactGraph>()
            .get_edge(plate, floor)
            .map(|edge| {
                if edge.collider1 == plate {
                    edge.body1
                } else {
                    edge.body2
                }
            })
    };
    assert_eq!(
        stored(&app),
        Some(None),
        "the pair stores no body for the plate"
    );

    let body = app
        .world_mut()
        .spawn((RigidBody::Dynamic, Transform::from_xyz(0.0, 0.05, 0.0)))
        .id();
    app.world_mut().entity_mut(plate).insert(ChildOf(body));
    app.world_mut().flush();
    assert_eq!(
        app.world().get::<ColliderOf>(plate).map(|of| of.body),
        Some(body)
    );
    assert_eq!(stored(&app), None, "the pair made under no body goes");

    step(&mut app, 1);
    assert_eq!(
        stored(&app),
        Some(Some(body)),
        "made again, under the body the plate rides"
    );
}

#[test]
fn restart_contacts_drops_a_colliders_pairs_wakes_its_body_and_pairs_it_again() {
    let mut app = create_app();
    count_starts(&mut app);
    let (floor, cube) = floor_and_cube(&mut app);
    step(&mut app, 20);
    assert_eq!(app.world().resource::<Starts>().0, vec![cube]);
    SleepBody(cube).apply(app.world_mut()).unwrap();

    RestartContacts(cube).apply(app.world_mut());
    assert!(
        !app.world().resource::<ContactGraph>().contains(floor, cube),
        "the pair goes at once"
    );
    assert!(
        app.world().get::<Sleeping>(cube).is_none(),
        "its body wakes"
    );

    step(&mut app, 1);
    assert!(app.world().resource::<ContactGraph>().contains(floor, cube));
    assert_eq!(
        app.world().resource::<Starts>().0,
        vec![cube, cube],
        "the touch starts again at the next step"
    );
}
