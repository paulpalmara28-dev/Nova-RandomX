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

use randomx::hash::RandomXLightV1;
use randomx::light_dataset::RANDOMX_CACHE_BLOCKS;

fn main() -> Result<(), String> {
    let options = Options::parse()?;
    let init = Instant::now();
    let engine = RandomXLightV1::new(KEY)?;
    options.run(
        "light",
        RANDOMX_CACHE_BLOCKS * 1024,
        init,
        |input, scratchpad, mode| engine.hash_in(input, scratchpad, mode),
    )
}
