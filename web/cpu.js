// CPU worker bootstrap (the logic is Rust: crates/perception/src/cpu_worker.rs). It runs the multi-threaded build of the package.
import init, { cpu_worker_start } from './pkg-mt/birdseye_perception.js';
await init();
cpu_worker_start();
