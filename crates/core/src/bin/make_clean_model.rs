//! Writes an untrained cleaning network (random weights, 0 steps) to the given file:
//!   cargo run --release -p birdseye-core --bin make_clean_model -- web/trained/fsd-cleaning-network-random.fsdclean
//!   cargo run --release -p birdseye-core --bin make_clean_model -- web/trained/fsd-cleaning-unet-wide-random.fsdclean wide
//! `wide` is the U-Net with 32/64/96/128 channels (about 0.94 million weights) for the bigger depth networks; without it the file has the
//! shape the page starts with (24/48/72/96, 0.53 million).
use birdseye_core::cleantrain::{layers_unet_wide, Net, CH_IN_DIFF};

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: make_clean_model <file> [wide]");
        std::process::exit(2);
    };
    let net = match args.next().as_deref() {
        None => Net::fresh(),
        Some("wide") => Net::from_layers(layers_unet_wide(CH_IN_DIFF)),
        Some(other) => {
            eprintln!("'{other}' is not a shape: say `wide` or nothing");
            std::process::exit(2);
        }
    };
    let bytes = net.to_bytes();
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
