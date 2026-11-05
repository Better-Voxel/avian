use core::f32::consts::FRAC_PI_2;
use core::time::Duration;

use approx::assert_relative_eq;
use bevy::{mesh::MeshPlugin, prelude::*, time::TimeUpdateStrategy};
use bevy_math::FloatPow;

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

    // Use 20 substeps.
    app.insert_resource(SubstepCount(20));

    // Use a gravity of 9.81 m/s².
    app.insert_resource(Gravity(Vector::NEG_Y * 9.81));

    // Configure the timestep.
    app.insert_resource(Time::<Fixed>::from_duration(Duration::from_secs_f32(
        TIMESTEP,
    )));
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(
        TIMESTEP,
    )));

    app
}

fn spawn_body(app: &mut App, mass: f32, angular_inertia: f32) -> EntityWorldMut<'_> {
    app.world_mut().spawn((
        RigidBody::Dynamic,
        Mass(mass),
        #[cfg(feature = "2d")]
        AngularInertia(angular_inertia),
        #[cfg(feature = "3d")]
        AngularInertia::new(Vec3::splat(angular_inertia)),
    ))
}

#[test]
fn apply_force() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a force of 9.81 N in the positive Y direction.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_force(Vector::Y * 9.81);
        }
    });

    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5).id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should not have moved.
    assert_relative_eq!(
        body_one_kg_ref.get::<Transform>().unwrap().translation.y,
        0.0,
        epsilon = 1e-6
    );

    // The 0.5 kg body should have moved by 1/2 * a * Δt².
    assert_relative_eq!(
        body_half_kg_ref.get::<Transform>().unwrap().translation.y,
        0.5 * 9.81 * duration.squared(),
        epsilon = 0.05
    );
}

#[test]
fn apply_local_force() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a force of 9.81 N in the local positive Y direction.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_local_force(Vector::Y * 9.81);
        }
    });

    // Rotate the 0.5 kg body by 90 degrees about the Z axis.
    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5)
        .insert(Transform::from_rotation(Quat::from_rotation_z(FRAC_PI_2)))
        .id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should not have moved.
    assert_relative_eq!(
        body_one_kg_ref.get::<Transform>().unwrap().translation.y,
        0.0,
        epsilon = 1e-6
    );

    // The 0.5 kg body should have moved by 1/2 * a * Δt² in the negative Y direction,
    // and by a ⋅ Δt² in the negative X direction.
    assert_relative_eq!(
        body_half_kg_ref.get::<Transform>().unwrap().translation,
        vec3(
            -9.81 * duration.squared(),
            -0.5 * 9.81 * duration.squared(),
            0.0
        ),
        epsilon = 0.05
    );
}

#[test]
fn apply_linear_impulse() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a linear impulse of 9.81 kg⋅m/s multiplied by the timestep in the positive Y direction.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_linear_impulse(Vector::Y * 9.81 * TIMESTEP);
        }
    });

    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5).id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should not have moved.
    assert_relative_eq!(
        body_one_kg_ref.get::<Transform>().unwrap().translation.y,
        0.0,
        epsilon = 0.5
    );

    // The 0.5 kg body should have moved by 1/2 * a * Δt².
    assert_relative_eq!(
        body_half_kg_ref.get::<Transform>().unwrap().translation.y,
        0.5 * 9.81 * duration.squared(),
        epsilon = 1.0
    );
}

#[test]
fn apply_local_linear_impulse() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a linear impulse of 9.81 m/s² multiplied by the timestep in the local positive Y direction.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_local_linear_impulse(Vector::Y * 9.81 * TIMESTEP);
        }
    });

    // Rotate the 0.5 kg body by 90 degrees about the Z axis.
    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5)
        .insert(Transform::from_rotation(Quat::from_rotation_z(FRAC_PI_2)))
        .id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should not have moved.
    assert_relative_eq!(
        body_one_kg_ref.get::<Transform>().unwrap().translation.y,
        0.0,
        epsilon = 0.5
    );

    // The 0.5 kg body should have moved by 1/2 * a * Δt² in the negative Y direction,
    // and by a ⋅ Δt² in the negative X direction.
    assert_relative_eq!(
        body_half_kg_ref.get::<Transform>().unwrap().translation,
        vec3(
            -9.81 * duration.squared(),
            -0.5 * 9.81 * duration.squared(),
            0.0
        ),
        epsilon = 2.0
    );
}

#[test]
fn apply_linear_acceleration() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a linear acceleration of 9.81 m/s² in the positive Y direction.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_linear_acceleration(Vector::Y * 9.81);
        }
    });

    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5).id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should not have moved.
    assert_relative_eq!(
        body_one_kg_ref.get::<Transform>().unwrap().translation.y,
        0.0,
        epsilon = 1e-6
    );

    // The 0.5 kg body should not have moved.
    assert_relative_eq!(
        body_half_kg_ref.get::<Transform>().unwrap().translation.y,
        0.0,
        epsilon = 1e-6
    );
}

#[test]
fn apply_local_linear_acceleration() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a linear acceleration of 9.81 m/s² in the local positive Y direction.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_local_linear_acceleration(Vector::Y * 9.81);
        }
    });

    // Rotate the 0.5 kg body by 90 degrees about the Z axis.
    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5)
        .insert(Transform::from_rotation(Quat::from_rotation_z(FRAC_PI_2)))
        .id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should not have moved.
    assert_relative_eq!(
        body_one_kg_ref.get::<Transform>().unwrap().translation.y,
        0.0,
        epsilon = 1e-6
    );

    // The 0.5 kg body should have moved by 1/2 * a * Δt² in both the negative X and Y directions.
    assert_relative_eq!(
        body_half_kg_ref.get::<Transform>().unwrap().translation,
        vec3(
            -0.5 * 9.81 * duration.squared(),
            -0.5 * 9.81 * duration.squared(),
            0.0
        ),
        epsilon = 0.05
    );
}

#[test]
fn apply_torque() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a torque of 1.5 N⋅m about the Z axis.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            #[cfg(feature = "2d")]
            forces.apply_torque(1.5);
            #[cfg(feature = "3d")]
            forces.apply_torque(Vector::Z * 1.5);
        }
    });

    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5).id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 1.5;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should have rotated by 1/2 * a * Δt² radians about the Z axis.
    let diff = body_one_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(0.5 * 1.5 * duration.squared()));
    assert!(diff < 0.1, "angle difference {diff} is not less than 0.1");

    // The 0.5 kg body should have rotated by a ⋅ Δt² radians about the Z axis.
    let diff = body_half_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(1.5 * duration.squared()));
    assert!(diff < 0.15, "angle difference {diff} is not less than 0.15");
}

#[test]
#[cfg(feature = "3d")]
fn apply_local_torque() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a torque of 1.5 N⋅m about the local Z axis.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_local_torque(Vector::Z * 1.5);
        }
    });

    // Rotate the 0.5 kg body by 90 degrees about the Y axis.
    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5)
        .insert(Transform::from_rotation(Quat::from_rotation_y(FRAC_PI_2)))
        .id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should have rotated by 1/2 * a * Δt² radians about the local Z axis.
    let diff = body_one_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(0.5 * 1.5 * duration.squared()));
    assert!(diff < 0.1, "angle difference {diff} is not less than 0.1");

    // The 0.5 kg body should have rotated by a ⋅ Δt² radians about the local Z axis.
    let diff = body_half_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(
            Quat::from_rotation_y(FRAC_PI_2) * Quat::from_rotation_z(1.5 * duration.squared()),
        );
    assert!(diff < 0.15, "angle difference {diff} is not less than 0.15");
}

#[test]
fn apply_angular_impulse() {
    let mut app = create_app();
    app.finish();

    // Continuously apply an angular impulse of 1.5 kg⋅m²/s multiplied by the timestep about the Z axis.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            #[cfg(feature = "2d")]
            forces.apply_angular_impulse(1.5 * TIMESTEP);
            #[cfg(feature = "3d")]
            forces.apply_angular_impulse(Vector::Z * 1.5 * TIMESTEP);
        }
    });

    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5).id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 1.5;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should have rotated by 1/2 * a * Δt² radians about the Z axis.
    let diff = body_one_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(0.5 * 1.5 * duration.squared()));
    assert!(diff < 0.1, "angle difference {diff} is not less than 0.1");

    // The 0.5 kg body should have rotated by a ⋅ Δt² radians about the Z axis.
    let diff = body_half_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(1.5 * duration.squared()));
    assert!(diff < 0.15, "angle difference {diff} is not less than 0.15");
}

#[test]
#[cfg(feature = "3d")]
fn apply_local_angular_impulse() {
    let mut app = create_app();
    app.finish();

    // Continuously apply an angular impulse of 1.5 kg⋅m²/s multiplied by the timestep about the local Z axis.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_local_angular_impulse(Vector::Z * 1.5 * TIMESTEP);
        }
    });

    // Rotate the 0.5 kg body by 90 degrees about the Y axis.
    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5)
        .insert(Transform::from_rotation(Quat::from_rotation_y(FRAC_PI_2)))
        .id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should have rotated by 1/2 * a * Δt² radians about the local Z axis.
    let diff = body_one_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(0.5 * 1.5 * duration.squared()));
    assert!(diff < 0.1, "angle difference {diff} is not less than 0.1");

    // The 0.5 kg body should have rotated by a ⋅ Δt² radians about the local Z axis.
    let diff = body_half_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(
            Quat::from_rotation_y(FRAC_PI_2) * Quat::from_rotation_z(1.5 * duration.squared()),
        );
    assert!(diff < 0.15, "angle difference {diff} is not less than 0.15");
}

#[test]
fn apply_angular_acceleration() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a torque of 1.5 rad/s² about the Z axis.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            #[cfg(feature = "2d")]
            forces.apply_angular_acceleration(1.5);
            #[cfg(feature = "3d")]
            forces.apply_angular_acceleration(Vector::Z * 1.5);
        }
    });

    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5).id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 1.5;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should have rotated by 1/2 * a * Δt² radians about the Z axis.
    let diff = body_one_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(0.5 * 1.5 * duration.squared()));
    assert!(diff < 0.1, "angle difference {diff} is not less than 0.1");

    // The 0.5 kg body should have rotated by 1/2 * a * Δt² radians about the Z axis.
    let diff = body_half_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(0.5 * 1.5 * duration.squared()));
    assert!(diff < 0.1, "angle difference {diff} is not less than 0.1");
}

#[test]
#[cfg(feature = "3d")]
fn apply_local_angular_acceleration() {
    let mut app = create_app();
    app.finish();

    // Continuously apply a torque of 1.5 rad/s² about the local Z axis.
    app.add_systems(FixedUpdate, |mut query: Query<Forces>| {
        for mut forces in query.iter_mut() {
            forces.apply_local_angular_acceleration(Vector::Z * 1.5);
        }
    });

    // Rotate the 0.5 kg body by 90 degrees about the Y axis.
    let body_one_kg = spawn_body(&mut app, 1.0, 1.0).id();
    let body_half_kg = spawn_body(&mut app, 0.5, 0.5)
        .insert(Transform::from_rotation(Quat::from_rotation_y(FRAC_PI_2)))
        .id();

    // Step by TIMESTEP seconds for 5 seconds.
    let duration = 5.0;
    let steps = (duration / TIMESTEP) as usize;

    // Initialize the app.
    app.update();

    for _ in 0..steps {
        app.update();
    }

    // Get the body after the simulation.
    let body_one_kg_ref = app.world().entity(body_one_kg);
    let body_half_kg_ref = app.world().entity(body_half_kg);

    // The 1 kg body should have rotated by 1/2 * a * Δt² radians about the local Z axis.
    let diff = body_one_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(Quat::from_rotation_z(0.5 * 1.5 * duration.squared()));
    assert!(diff < 0.1, "angle difference {diff} is not less than 0.1");

    // The 0.5 kg body should have rotated by 1/2 * a * Δt² radians about the local Z axis.
    let diff = body_half_kg_ref
        .get::<Transform>()
        .unwrap()
        .rotation
        .angle_between(
            Quat::from_rotation_y(FRAC_PI_2)
                * Quat::from_rotation_z(0.5 * 1.5 * duration.squared()),
        );
    assert!(diff < 0.1, "angle difference {diff} is not less than 0.1");
}

#[test]
fn constant_force_does_not_pile_up_on_a_sleeping_body() {
    let mut app = create_app();
    app.insert_resource(Gravity::ZERO);
    app.finish();

    // A 1 kg body pushed by a constant 1 N along X.
    let body = spawn_body(&mut app, 1.0, 1.0)
        .insert(ConstantForce(Vector::X))
        .id();

    // Initialize the app, then let the force act for a while.
    app.update();
    for _ in 0..10 {
        app.update();
    }

    // Put the body to sleep under the force and keep it asleep for many steps.
    app.world_mut().commands().queue(SleepBody(body));
    app.world_mut().flush();
    for _ in 0..100 {
        app.update();
    }
    assert!(app.world().entity(body).contains::<Sleeping>());

    // Wake it and step once.
    let before = app.world().entity(body).get::<LinearVelocity>().unwrap().0;
    app.world_mut().commands().queue(WakeBody(body));
    app.world_mut().flush();
    app.update();
    let after = app.world().entity(body).get::<LinearVelocity>().unwrap().0;

    // The step it wakes in adds one step of the force, a = F / m, and nothing
    // gathered while it slept.
    assert_relative_eq!(after - before, Vector::X * TIMESTEP, epsilon = 1e-6);
}

#[test]
fn force_on_a_sleeping_body_acts_in_the_step_it_wakes_in() {
    #[derive(Resource)]
    struct Push(bool);

    let mut app = create_app();
    app.insert_resource(Gravity::ZERO);
    app.insert_resource(Push(false));
    app.finish();

    // One push of 2 N along X, in the fixed step the flag is raised for.
    app.add_systems(
        FixedUpdate,
        |mut push: ResMut<Push>, mut query: Query<Forces>| {
            if core::mem::take(&mut push.0) {
                for mut forces in query.iter_mut() {
                    forces.apply_force(Vector::X * 2.0);
                }
            }
        },
    );

    let body = spawn_body(&mut app, 1.0, 1.0).id();

    // At rest without gravity, the body falls asleep.
    app.update();
    for _ in 0..100 {
        app.update();
    }
    assert!(app.world().entity(body).contains::<Sleeping>());

    // The push wakes the body, and acts on it in the step it wakes in.
    app.world_mut().resource_mut::<Push>().0 = true;
    for _ in 0..3 {
        app.update();
    }
    assert!(!app.world().entity(body).contains::<Sleeping>());
    assert_relative_eq!(
        app.world().entity(body).get::<LinearVelocity>().unwrap().0,
        Vector::X * 2.0 * TIMESTEP,
        epsilon = 1e-6
    );
}
