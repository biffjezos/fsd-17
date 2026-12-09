//! `cargo run -p birdseye-core --bin logcheck -- ride.jsonl` : sanity report for a recorded ride log.
fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: logcheck <ride.jsonl>");
        std::process::exit(2)
    });
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(2)
    });
    println!("{path}");
    print!("{}", birdseye_core::report::report(&text));
}
