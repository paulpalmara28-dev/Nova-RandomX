#[path = "../benchmark/randomx.rs"]
mod benchmark;
#[path = "../crypto/mod.rs"]
mod crypto;
#[path = "../memory/mod.rs"]
mod memory;
#[path = "../randomx/mod.rs"]
mod randomx;
#[path = "../superscalar/mod.rs"]
mod superscalar;
#[path = "../vm/mod.rs"]
mod vm;

use benchmark::{KEY, Options};
use std::time::Instant;

use randomx::full_dataset::DATASET_TOTAL_SIZE;
use randomx::full_hash::RandomXFullV1;

fn main() -> Result<(), String> {
    let options = Options::parse()?;
    let init = Instant::now();
    let engine = RandomXFullV1::new(KEY, options.init_threads)?;
    options.run(
        "full",
        DATASET_TOTAL_SIZE,
        init,
        |input, scratchpad, mode| engine.hash_in(input, scratchpad, mode),
    )
}
