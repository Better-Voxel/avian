use core::time::Duration;

use bevy::{mesh::MeshPlugin, prelude::*, time::TimeUpdateStrategy};

use crate::{dynamics::solver::SolverConfig, math::Vector, prelude::*};

const TIMESTEP: f32 = 1.0 / 64.0;

/// An app whose contacts take at most `passes` normal passes a stage.
fn create_app(passes: usize) -> App {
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
    app.insert_resource(SolverConfig {
        impact_iterations: passes,
        ..default()
    });
    app.finish();
    app.cleanup();
    app
}

/// A static floor whose top is at y 0.
fn floor(app: &mut App) -> Entity {
    app.world_mut()
        .spawn((
            RigidBody::Static,
            Collider::cuboid(20.0, 1.0, 20.0),
            Friction::new(0.3),
            Transform::from_xyz(0.0, -0.5, 0.0),
        ))
        .id()
}

/// A unit cube with unbounded speculative contacts, its bottom `height` above the floor at `x`.
fn cube(app: &mut App, x: f32, height: f32) -> Entity {
    app.world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(1.0, 1.0, 1.0),
            Friction::new(0.3),
            SpeculativeCcd::MAX,
            Transform::from_xyz(x, 0.5 + height, 0.0),
        ))
        .id()
}

/// The cube's velocity after the step it lands in: the first after a fall faster than one unit
/// a second that leaves it falling slower.
fn landing(app: &mut App, cube: Entity) -> Vector {
    let mut falling = false;
    for _ in 0..600 {
        app.update();
        let velocity = app.world().get::<LinearVelocity>(cube).unwrap().0;
        if falling && velocity.y > -1.0 {
            return velocity;
        }
        falling = velocity.y < -1.0;
    }
    panic!("the cube never landed");
}

/// A cube landing flat leaves the step it lands in moving straight, from every height: its
/// normal points share the impact before friction acts. With one pass the first points stop it,
/// it spins, and friction turns the spin into a sideways push of up to 5 % of its speed.
#[test]
fn a_cube_landing_flat_is_not_pushed_sideways() {
    let sideways: Vec<f32> = (1..=20)
        .map(|step| {
            let mut app = create_app(8);
            floor(&mut app);
            let cube = cube(&mut app, 0.0, step as f32 * 0.5);
            let velocity = landing(&mut app, cube);
            Vector::new(velocity.x, 0.0, velocity.z).length()
        })
        .collect();
    let worst = sideways.iter().copied().fold(0.0, f32::max);
    assert!(
        worst < 0.1,
        "sideways after the landing, by half-unit heights: {sideways:?}"
    );
}

/// A resting contact and a sliding one take one pass whatever the cap: the bodies step as they
/// do at the cap of 1, bit for bit.
#[test]
fn resting_and_sliding_contacts_take_one_pass() {
    let run = |passes| {
        let mut app = create_app(passes);
        floor(&mut app);
        let resting = cube(&mut app, -3.0, 0.0);
        let sliding = cube(&mut app, 3.0, 0.0);
        app.world_mut()
            .entity_mut(sliding)
            .insert(LinearVelocity(Vector::X * 4.0));
        for _ in 0..120 {
            app.update();
        }
        [resting, sliding].map(|body| {
            let world = app.world();
            (
                world.get::<Position>(body).copied(),
                world.get::<Rotation>(body).copied(),
                world.get::<LinearVelocity>(body).copied(),
                world.get::<AngularVelocity>(body).copied(),
            )
        })
    };
    assert_eq!(run(1), run(8));
}

/// A landing's contact reports one impulse however many passes it took: a further pass corrects
/// the impulse, it does not add it again. The passes share it between the stages a little
/// differently, so the two agree within a tenth, not to the bit.
#[test]
fn a_landing_reports_its_impulse_once_whatever_its_passes() {
    let impulse = |passes| {
        let mut app = create_app(passes);
        let floor = floor(&mut app);
        let cube = cube(&mut app, 0.0, 5.0);
        landing(&mut app, cube);
        let (_, pair) = app
            .world()
            .resource::<ContactGraph>()
            .get(floor, cube)
            .expect("the cube landed on the floor");
        pair.manifolds
            .iter()
            .flat_map(|manifold| &manifold.points)
            .map(|point| point.normal_impulse)
            .sum::<f32>()
    };
    let (one, many) = (impulse(1), impulse(8));
    assert!(
        (many / one - 1.0).abs() < 0.1,
        "the landing's impulse: {one} in one pass, {many} in up to eight"
    );
}

/// The most `body`'s vertical speed reads at the end of a step, over `steps` steps.
fn most_vertical_speed(app: &mut App, body: Entity, steps: usize) -> f32 {
    let mut most = 0.0f32;
    for _ in 0..steps {
        app.update();
        most = most.max(app.world().get::<LinearVelocity>(body).unwrap().0.y.abs());
    }
    most
}

/// A ball spinning in place on a frictionless floor stands on it: the separation is measured
/// from the center its surface curves about, which the spin leaves where it is. A point of the
/// surface turned with the ball lifts off the floor; the ball falls into that gap and starts the
/// next step closing on the floor. (A cylinder spinning so on its side is not read here: parry
/// finds no contact for it at some turns, and it falls a step for that.)
#[test]
fn a_ball_spinning_in_place_reads_no_gap() {
    let mut app = create_app(1);
    app.world_mut().spawn((
        RigidBody::Static,
        Collider::cuboid(20.0, 1.0, 20.0),
        Friction::ZERO,
        Transform::from_xyz(0.0, -0.5, 0.0),
    ));
    let ball = app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::sphere(0.5),
            Friction::ZERO,
            Transform::from_xyz(0.0, 0.5, 0.0),
            AngularVelocity(Vector::Z * 40.0),
        ))
        .id();
    most_vertical_speed(&mut app, ball, 30);
    let read = most_vertical_speed(&mut app, ball, 60);
    assert!(
        read < 0.01,
        "spinning in place, the ball moves up or down at {read}"
    );
}

/// A body a joint holds starts each step closing on the contact it stands on with what the
/// joint's last correction left in its velocity, which is no landing. A jointed cube standing on
/// the floor, sent down at 5 units a second, is not thrown up; a free cube standing beside it,
/// sent down the same, bounces off at half of it.
#[test]
fn a_jointed_body_standing_on_its_contact_is_not_thrown_up() {
    let mut app = create_app(1);
    app.world_mut().spawn((
        RigidBody::Static,
        Collider::cuboid(20.0, 1.0, 20.0),
        Restitution::new(0.5),
        Transform::from_xyz(0.0, -0.5, 0.0),
    ));
    let cube = |app: &mut App, x: f32| {
        app.world_mut()
            .spawn((
                RigidBody::Dynamic,
                Collider::cuboid(1.0, 1.0, 1.0),
                Restitution::new(0.5),
                SleepingDisabled,
                Transform::from_xyz(x, 0.5, 0.0),
            ))
            .id()
    };
    let (held, other, free) = (
        cube(&mut app, -0.6),
        cube(&mut app, 0.6),
        cube(&mut app, 5.0),
    );
    app.world_mut()
        .spawn(RevoluteJoint::new(held, other).with_anchor(Vector::new(0.0, 0.5, 0.0)));
    for _ in 0..60 {
        app.update();
    }
    for body in [held, free] {
        app.world_mut().get_mut::<LinearVelocity>(body).unwrap().0 = Vector::NEG_Y * 5.0;
    }
    app.update();
    let [held, free] =
        [held, free].map(|body| app.world().get::<LinearVelocity>(body).unwrap().0.y);
    assert!(
        held < 0.5 && free > 2.0,
        "sent down at 5: the jointed cube leaves at {held}, the free one at {free}"
    );
}
