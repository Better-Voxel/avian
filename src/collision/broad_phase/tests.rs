use core::time::Duration;

use bevy::{mesh::MeshPlugin, prelude::*, time::TimeUpdateStrategy};

use crate::prelude::*;

const TIMESTEP: f32 = 1.0 / 64.0;

fn create_app(config: BroadPhaseConfig) -> App {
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
    app.insert_resource(config);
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

/// A static sensor inside a static block, and a dynamic cube inside the
/// sensor, held in place.
fn sensor_in_a_block(app: &mut App) -> (Entity, Entity, Entity) {
    let block = app
        .world_mut()
        .spawn((
            RigidBody::Static,
            Collider::cuboid(4.0, 4.0, 4.0),
            Transform::default(),
        ))
        .id();
    let sensor = app
        .world_mut()
        .spawn((
            RigidBody::Static,
            Collider::cuboid(2.0, 2.0, 2.0),
            Sensor,
            Transform::default(),
        ))
        .id();
    let cube = app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(0.5, 0.5, 0.5),
            GravityScale(0.0),
            Transform::default(),
        ))
        .id();
    for _ in 0..2 {
        app.update();
    }
    (block, sensor, cube)
}

#[test]
fn a_static_sensor_pairs_with_a_static_body_by_default() {
    let mut app = create_app(BroadPhaseConfig::default());
    let (block, sensor, _) = sensor_in_a_block(&mut app);
    assert!(
        app.world()
            .resource::<ContactGraph>()
            .contains(sensor, block)
    );
}

#[test]
fn without_static_sensor_pairs_a_static_sensor_pairs_only_with_what_is_not_static() {
    let mut app = create_app(BroadPhaseConfig {
        static_sensor_pairs: false,
    });
    let (block, sensor, cube) = sensor_in_a_block(&mut app);
    let graph = app.world().resource::<ContactGraph>();
    assert!(
        !graph.contains(sensor, block),
        "two static bodies never pair"
    );
    assert!(graph.contains(sensor, cube), "a dynamic body still does");
}
