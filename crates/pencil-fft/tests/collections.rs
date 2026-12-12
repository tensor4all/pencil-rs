#![cfg(feature = "distributed")]

use mpi::topology::Communicator;
use pencil_array::MpiTopology;

mod collections_unified;

#[test]
fn collections_one_mpi_binary() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let topology = MpiTopology::<1>::new(&world, [world.size() as usize]).unwrap();
    collections_unified::run(&topology);
}
