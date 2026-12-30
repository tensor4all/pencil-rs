use std::{ops::Range, sync::Arc};

use mpi::traits::*;

use crate::{MpiTopology, Pencil, PencilError, TopologyError};

fn part(length: usize, coordinate: usize, parts: usize) -> Range<usize> {
    length * coordinate / parts..length * (coordinate + 1) / parts
}

#[test]
#[ignore = "run in an isolated MPI test process"]
fn ranges_at_returns_the_floor_rule_box() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let grid = match world.size() {
        1 => [1, 1],
        4 => [2, 2],
        other => panic!("run this test with mpiexec -n 1 or -n 4, got {other}"),
    };
    let topology = MpiTopology::<2>::new(&world, grid).unwrap();
    // Topology axis 0 cuts spatial axis 2 and topology axis 1 cuts spatial axis 0.
    let pencil = Pencil::<3, 2>::new(Arc::clone(&topology), [9, 5, 8], [2, 0]).unwrap();
    for i in 0..grid[0] {
        for j in 0..grid[1] {
            assert_eq!(
                pencil.ranges_at([i, j]).unwrap(),
                [part(9, j, grid[1]), 0..5, part(8, i, grid[0])],
            );
        }
    }
    for (axis, coords) in [[grid[0], 0], [0, grid[1]]].into_iter().enumerate() {
        assert_eq!(
            pencil.ranges_at(coords).unwrap_err(),
            PencilError::Topology(TopologyError::CoordinateOutOfBounds {
                axis,
                coordinate: grid[axis],
                extent: grid[axis],
            }),
        );
    }
}
