use super::argon2_init::{RANDOMX_MEMORY_KIB, first_blocks, randomx_initial_hash};
use super::argon2d::{Argon2Block, fill_segment};

pub fn generate_cache(key: &[u8], memory_blocks: usize, passes: u32) -> Vec<Argon2Block> {
    assert!(memory_blocks >= 8);
    assert_eq!(memory_blocks % 4, 0);
    assert!(memory_blocks <= u32::MAX as usize);
    assert!(passes > 0);

    let h0 = if memory_blocks == RANDOMX_MEMORY_KIB as usize && passes == 3 {
        randomx_initial_hash(key, 0)
    } else {
        // Para pruebas reducidas, Argon2 debe recibir
        // el tamaño real de memoria y las pasadas elegidas.
        super::argon2_init::initial_hash(
            key,
            super::argon2_init::RANDOMX_SALT,
            1,
            0,
            memory_blocks as u32,
            passes,
            super::argon2_init::ARGON2_VERSION,
            super::argon2_init::ARGON2_D,
        )
    };

    let (first, second) = first_blocks(&h0, 0);

    let mut memory = vec![[0u64; 128]; memory_blocks];

    for (index, bytes) in [first, second].iter().enumerate() {
        for (word_index, chunk) in bytes.chunks_exact(8).enumerate() {
            memory[index][word_index] = u64::from_le_bytes(chunk.try_into().unwrap());
        }
    }

    for pass in 0..passes {
        for slice in 0..4 {
            fill_segment(&mut memory, pass, slice);
        }
    }

    memory
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduced_cache_is_deterministic() {
        let a = generate_cache(b"DEEPHASH", 32, 3);
        let b = generate_cache(b"DEEPHASH", 32, 3);

        assert_eq!(a, b);
        assert_eq!(a.len(), 32);
    }

    #[test]
    #[ignore = "Genera 256 MiB y ejecuta tres pasadas"]
    fn full_randomx_cache() {
        let start = std::time::Instant::now();

        let cache = generate_cache(b"DEEPHASH", RANDOMX_MEMORY_KIB as usize, 3);

        println!("Bloques: {}", cache.len());
        println!("Memoria: {} MiB", cache.len() / 1024);
        println!("Tiempo: {:.3?}", start.elapsed());

        for index in [0, 1, 65535, 131072, 262143] {
            println!(
                "Bloque {index}, primeras 4 palabras: {:016x} {:016x} {:016x} {:016x}",
                cache[index][0], cache[index][1], cache[index][2], cache[index][3],
            );
        }
    }
}

#[cfg(test)]
mod official_cache_tests {
    use super::*;

    fn block_hex(block: &Argon2Block) -> String {
        let mut output = String::with_capacity(2048);

        for word in block {
            for byte in word.to_le_bytes() {
                output.push_str(&format!("{byte:02x}"));
            }
        }

        output
    }

    #[test]
    #[ignore = "Genera la caché completa de 256 MiB"]
    fn matches_randomx_full_cache() {
        let vectors = include_str!("../../tests/vectors/randomx_full_cache.txt");

        let cache = generate_cache(b"DEEPHASH", RANDOMX_MEMORY_KIB as usize, 3);

        let mut count = 0;

        for line in vectors.lines() {
            let (index_text, expected) = line.split_once(' ').unwrap();

            let index: usize = index_text.parse().unwrap();

            assert_eq!(
                block_hex(&cache[index]),
                expected,
                "Diferencia en bloque {index}"
            );

            count += 1;
        }

        assert_eq!(count, 5);
    }
}
