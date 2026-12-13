//! Writes an untrained cleaning network (random weights, 0 steps) to the given file:
//!   cargo run --release -p birdseye-core --bin make_clean_model -- web/trained/fsd-cleaning-network-random.fsdclean
use birdseye_core::cleantrain::Net;

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: make_clean_model <file>");
        std::process::exit(2);
    };
    let bytes = Net::fresh().to_bytes();
    std::fs::write(&path, &bytes).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1);
    });
    let back = Net::from_bytes(&bytes).expect("the file reads back");
    assert_eq!(back.steps, 0);
    println!(
        "{path}: {} bytes, {} weights, 0 steps",
        bytes.len(),
        back.params.len()
    );
}
