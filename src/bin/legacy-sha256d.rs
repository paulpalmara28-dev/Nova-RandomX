#[path = "../crypto/mod.rs"]
mod crypto;
#[path = "../memory/mod.rs"]
mod memory;
#[path = "../vm/mod.rs"]
mod vm;
use sha2::{Digest, Sha256};
use std::time::Instant;

const HEADER_SIZE: usize = 80;

fn sha256d(data: &[u8]) -> [u8; 32] {
    let first = Sha256::digest(data);
    Sha256::digest(first).into()
}

fn meets_target(hash: &[u8; 32], leading_zero_bits: u32) -> bool {
    let mut remaining = leading_zero_bits;

    for &byte in hash {
        if remaining == 0 {
            return true;
        }

        let bits = remaining.min(8);

        if byte >> (8 - bits) != 0 {
            return false;
        }

        remaining -= bits;
    }

    remaining == 0
}

fn main() {
    println!("==================================");
    println!("       DEEPHASH ENGINE v0.1");
    println!("==================================");
    println!("Algorithm: SHA-256d (test engine)");
    println!("Hardware: Intel Core i5-10500");

    let mut header = [0u8; HEADER_SIZE];
    let difficulty_bits = 20;
    let max_attempts = 10_000_000u32;

    let start = Instant::now();
    let mut found = false;
    let mut attempts = 0u32;

    for nonce in 0..max_attempts {
        header[76..80].copy_from_slice(&nonce.to_le_bytes());

        let hash = sha256d(&header);
        attempts += 1;

        if meets_target(&hash, difficulty_bits) {
            println!("\n[BLOCK CANDIDATE FOUND]");
            println!("Nonce: {}", nonce);
            println!("Hash: {:02x?}", hash);
            println!("Leading zero bits required: {}", difficulty_bits);
            found = true;
            break;
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    let hashrate = attempts as f64 / elapsed.max(1e-9);

    println!("\n----------- RESULTS ------------");
    println!("Attempts: {}", attempts);
    println!("Elapsed: {:.4} seconds", elapsed);
    println!("Hashrate: {:.2} H/s", hashrate);
    println!("Success: {}", found);
    println!("--------------------------------");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256d_known_vector() {
        let header = [0u8; 80];
        let actual = sha256d(&header);
        let expected = [
            0x4b, 0xe7, 0x57, 0x0e, 0x8f, 0x70, 0xeb, 0x09, 0x36, 0x40, 0xc8, 0x46, 0x82, 0x74,
            0xba, 0x75, 0x97, 0x45, 0xa7, 0xaa, 0x2b, 0x7d, 0x25, 0xab, 0x1e, 0x04, 0x21, 0xb2,
            0x59, 0x84, 0x50, 0x14,
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn difficulty_check() {
        assert!(meets_target(&[0u8; 32], 20));
        assert!(!meets_target(&[0xffu8; 32], 20));
    }
}
#[path = "../superscalar/mod.rs"]
mod superscalar;

#[path = "../randomx/mod.rs"]
mod randomx;
