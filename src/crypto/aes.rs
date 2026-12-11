#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m128i, _mm_aesdec_si128, _mm_aesenc_si128, _mm_loadu_si128, _mm_set_epi32, _mm_storeu_si128,
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn fill_inner(state: &mut [u8; 64], output: &mut [u8]) {
    // SAFETY: AES-NI habilitado por target_feature; los punteros apuntan a buffers válidos.
    unsafe {
        let keys = [
            _mm_set_epi32(
                0xb4f44917u32 as i32,
                0xdbb5552bu32 as i32,
                0x62716609u32 as i32,
                0x6daca553u32 as i32,
            ),
            _mm_set_epi32(
                0x0da1dc4eu32 as i32,
                0x1725d378u32 as i32,
                0x846a710du32 as i32,
                0x6d7caf07u32 as i32,
            ),
            _mm_set_epi32(
                0x3e20e345u32 as i32,
                0xf4c0794fu32 as i32,
                0x9f947ec6u32 as i32,
                0x3f1262f1u32 as i32,
            ),
            _mm_set_epi32(
                0x49169154u32 as i32,
                0x16314c88u32 as i32,
                0xb1ba317cu32 as i32,
                0x6aef8135u32 as i32,
            ),
        ];

        let mut lanes: [__m128i; 4] = [
            _mm_loadu_si128(state.as_ptr().add(0) as *const __m128i),
            _mm_loadu_si128(state.as_ptr().add(16) as *const __m128i),
            _mm_loadu_si128(state.as_ptr().add(32) as *const __m128i),
            _mm_loadu_si128(state.as_ptr().add(48) as *const __m128i),
        ];

        for chunk in output.chunks_exact_mut(64) {
            lanes[0] = _mm_aesdec_si128(lanes[0], keys[0]);
            lanes[1] = _mm_aesenc_si128(lanes[1], keys[1]);
            lanes[2] = _mm_aesdec_si128(lanes[2], keys[2]);
            lanes[3] = _mm_aesenc_si128(lanes[3], keys[3]);

            for (i, lane) in lanes.iter().enumerate() {
                _mm_storeu_si128(chunk.as_mut_ptr().add(i * 16) as *mut __m128i, *lane);
            }
        }

        for (i, lane) in lanes.iter().enumerate() {
            _mm_storeu_si128(state.as_mut_ptr().add(i * 16) as *mut __m128i, *lane);
        }
    }
}

pub fn fill_aes_1rx4(state: &mut [u8; 64], output: &mut [u8]) -> Result<(), &'static str> {
    if output.len() % 64 != 0 {
        return Err("La salida debe ser multiplo de 64 bytes");
    }

    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("aes") {
            return Err("Este procesador no soporta AES-NI");
        }

        // SAFETY: Se comprueba AES-NI antes de llamar a fill_inner.
        unsafe { fill_inner(state, output) };
        Ok(())
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (state, output);
        Err("Arquitectura no compatible")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn randomx_aes_generator_vector() {
        let initial: [u8; 32] = [
            0x6c, 0x19, 0x53, 0x6e, 0xb2, 0xde, 0x31, 0xb6, 0xc0, 0x06, 0x5f, 0x7f, 0x11, 0x6e,
            0x86, 0xf9, 0x60, 0xd8, 0xaf, 0x0c, 0x57, 0x21, 0x0a, 0x65, 0x84, 0xc3, 0x23, 0x7b,
            0x9d, 0x06, 0x4d, 0xc7,
        ];

        let mut state = [0u8; 64];
        state[..32].copy_from_slice(&initial);

        let mut output = [0u8; 64];
        fill_aes_1rx4(&mut state, &mut output).unwrap();

        let hex: String = output[..32].iter().map(|b| format!("{b:02x}")).collect();

        assert_eq!(
            hex,
            "fa89397dd6ca422513aeadba3f124b5540324c4ad4b6db434394307a17c833ab"
        );

        assert_eq!(state, output);
    }

    #[test]
    fn generator_continuation() {
        let mut state_a = [0u8; 64];
        let mut state_b = [0u8; 64];

        let mut combined = [0u8; 128];
        fill_aes_1rx4(&mut state_a, &mut combined).unwrap();

        let mut first = [0u8; 64];
        let mut second = [0u8; 64];

        fill_aes_1rx4(&mut state_b, &mut first).unwrap();
        fill_aes_1rx4(&mut state_b, &mut second).unwrap();

        assert_eq!(&combined[..64], &first);
        assert_eq!(&combined[64..], &second);
        assert_eq!(state_a, state_b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn fill_4rx4_inner(state: &[u8; 64], output: &mut [u8]) {
    use std::arch::x86_64::{
        __m128i, _mm_aesdec_si128, _mm_aesenc_si128, _mm_loadu_si128, _mm_set_epi32,
        _mm_storeu_si128,
    };

    // Mismo orden de argumentos que RandomX: _mm_set_epi32.
    let words: [[u32; 4]; 8] = [
        [0x99e5d23f, 0x2f546d2b, 0xd1833ddb, 0x6421aadd],
        [0xa5dfcde5, 0x06f79d53, 0xb6913f55, 0xb20e3450],
        [0x171c02bf, 0x0aa4679f, 0x515e7baf, 0x5c3ed904],
        [0xd8ded291, 0xcd673785, 0xe78f5d08, 0x85623763],
        [0x229effb4, 0x3d518b6d, 0xe3d6a7a6, 0xb5826f73],
        [0xb272b7d2, 0xe9024d4e, 0x9c10b3d9, 0xc7566bf3],
        [0xf63befa7, 0x2ba9660a, 0xf765a38b, 0xf273c9e7],
        [0xc0b0762d, 0x0c06d1fd, 0x915839de, 0x7a7cd609],
    ];

    let keys: [__m128i; 8] =
        words.map(|w| _mm_set_epi32(w[0] as i32, w[1] as i32, w[2] as i32, w[3] as i32));

    // SAFETY: los accesos están dentro de los 64 bytes de state.
    let mut lanes: [__m128i; 4] = unsafe {
        [
            _mm_loadu_si128(state.as_ptr().add(0) as *const __m128i),
            _mm_loadu_si128(state.as_ptr().add(16) as *const __m128i),
            _mm_loadu_si128(state.as_ptr().add(32) as *const __m128i),
            _mm_loadu_si128(state.as_ptr().add(48) as *const __m128i),
        ]
    };

    for chunk in output.chunks_exact_mut(64) {
        for round in 0..4 {
            lanes[0] = _mm_aesdec_si128(lanes[0], keys[round]);
            lanes[1] = _mm_aesenc_si128(lanes[1], keys[round]);
            lanes[2] = _mm_aesdec_si128(lanes[2], keys[round + 4]);
            lanes[3] = _mm_aesenc_si128(lanes[3], keys[round + 4]);
        }

        // SAFETY: cada escritura ocupa 16 bytes dentro del bloque de 64.
        unsafe {
            for (i, lane) in lanes.iter().enumerate() {
                _mm_storeu_si128(chunk.as_mut_ptr().add(i * 16) as *mut __m128i, *lane);
            }
        }
    }
}

pub fn fill_aes_4rx4(state: &[u8; 64], output: &mut [u8]) -> Result<(), &'static str> {
    if output.len() % 64 != 0 {
        return Err("La salida debe ser multiplo de 64 bytes");
    }

    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("aes") {
            return Err("Este procesador no soporta AES-NI");
        }

        // SAFETY: AES-NI comprobado antes de llamar.
        unsafe { fill_4rx4_inner(state, output) };
        Ok(())
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (state, output);
        Err("Arquitectura no compatible")
    }
}

#[cfg(test)]
mod aes_4rx4_tests {
    use super::*;

    #[test]
    fn deterministic_output() {
        let state = [0x42u8; 64];

        let mut a = [0u8; 256];
        let mut b = [0u8; 256];

        fill_aes_4rx4(&state, &mut a).unwrap();
        fill_aes_4rx4(&state, &mut b).unwrap();

        assert_eq!(a, b);
        assert_ne!(a[..64], a[64..128]);
    }

    #[test]
    fn state_is_unchanged() {
        let state = [0xA5u8; 64];
        let original = state;

        let mut output = [0u8; 128];
        fill_aes_4rx4(&state, &mut output).unwrap();

        assert_eq!(state, original);
    }

    #[test]
    fn rejects_invalid_output_size() {
        let state = [0u8; 64];
        let mut output = [0u8; 65];

        assert!(fill_aes_4rx4(&state, &mut output).is_err());
    }
}

#[cfg(test)]
mod reference_comparison_tests {
    use super::*;

    #[test]
    fn aes_4rx4_matches_randomx_reference() {
        let expected = include_str!("../../tests/vectors/randomx_aes_4rx4_256.hex");

        let state = [0x42u8; 64];
        let mut output = [0u8; 256];

        fill_aes_4rx4(&state, &mut output).unwrap();

        let actual: String = output.iter().map(|b| format!("{b:02x}")).collect();

        assert_eq!(actual, expected.trim());
    }
}

// RandomX hashAes1Rx4: procesa bloques de 64 bytes y devuelve 64 bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hash_1rx4_inner(input: &[u8], output: &mut [u8; 64]) {
    use std::arch::x86_64::{
        __m128i, _mm_aesdec_si128, _mm_aesenc_si128, _mm_loadu_si128, _mm_set_epi32,
        _mm_storeu_si128,
    };

    let words: [[u32; 4]; 4] = [
        [0xd7983aad, 0xcc82db47, 0x9fa856de, 0x92b52c0d],
        [0xace78057, 0xf59e125a, 0x15c7b798, 0x338d996e],
        [0xe8a07ce4, 0x5079506b, 0xae62c7d0, 0x6a770017],
        [0x7e994948, 0x79a10005, 0x07ad828d, 0x630a240c],
    ];

    let mut state: [__m128i; 4] =
        words.map(|w| _mm_set_epi32(w[0] as i32, w[1] as i32, w[2] as i32, w[3] as i32));

    let xkey0 = _mm_set_epi32(
        0x06890201,
        0x90dc56bf_u32 as i32,
        0x8b24949f_u32 as i32,
        0xf6fa8389_u32 as i32,
    );

    let xkey1 = _mm_set_epi32(
        0xed18f99b_u32 as i32,
        0xee1043c6_u32 as i32,
        0x51f4e03c,
        0x61b263d1,
    );

    for chunk in input.chunks_exact(64) {
        // SAFETY: cada lectura ocupa 16 bytes del bloque de 64.
        unsafe {
            for i in 0..4 {
                let key = _mm_loadu_si128(chunk.as_ptr().add(i * 16) as *const __m128i);

                state[i] = if i % 2 == 0 {
                    _mm_aesenc_si128(state[i], key)
                } else {
                    _mm_aesdec_si128(state[i], key)
                };
            }
        }
    }

    for key in [xkey0, xkey1] {
        state[0] = _mm_aesenc_si128(state[0], key);
        state[1] = _mm_aesdec_si128(state[1], key);
        state[2] = _mm_aesenc_si128(state[2], key);
        state[3] = _mm_aesdec_si128(state[3], key);
    }

    // SAFETY: cuatro escrituras de 16 bytes dentro de output.
    unsafe {
        for (i, lane) in state.iter().enumerate() {
            _mm_storeu_si128(output.as_mut_ptr().add(i * 16) as *mut __m128i, *lane);
        }
    }
}

pub fn hash_aes_1rx4(input: &[u8]) -> Result<[u8; 64], &'static str> {
    if input.len() % 64 != 0 {
        return Err("La entrada debe ser multiplo de 64 bytes");
    }

    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("aes") {
            return Err("Este procesador no soporta AES-NI");
        }

        let mut output = [0u8; 64];

        // SAFETY: se comprobó soporte AES-NI.
        unsafe { hash_1rx4_inner(input, &mut output) };

        Ok(output)
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        Err("Arquitectura no compatible")
    }
}

#[cfg(test)]
mod aes_hash_tests {
    use super::*;

    #[test]
    fn deterministic_hash() {
        let input = [0x42u8; 128];

        let a = hash_aes_1rx4(&input).unwrap();
        let b = hash_aes_1rx4(&input).unwrap();

        assert_eq!(a, b);
    }

    #[test]
    fn input_changes_hash() {
        let a = [0u8; 64];
        let mut b = [0u8; 64];
        b[0] = 1;

        assert_ne!(hash_aes_1rx4(&a).unwrap(), hash_aes_1rx4(&b).unwrap());
    }

    #[test]
    fn rejects_invalid_input_size() {
        assert!(hash_aes_1rx4(&[0u8; 65]).is_err());
    }
}

#[cfg(test)]
mod hash_reference_tests {
    use super::*;

    #[test]
    fn matches_randomx_official_hash() {
        let vectors = include_str!("../../tests/vectors/randomx_hash_1rx4.hex");

        let input: Vec<u8> = (0..256).map(|i| i as u8).collect();

        let mut count = 0;

        for line in vectors.lines() {
            let (size, expected) = line.split_once(' ').expect("Vector invalido");

            let size: usize = size.parse().unwrap();

            let result = hash_aes_1rx4(&input[..size]).unwrap();

            let actual: String = result.iter().map(|b| format!("{b:02x}")).collect();

            assert_eq!(actual, expected, "Diferencia con RandomX para {size} bytes");

            count += 1;
        }

        assert_eq!(count, 4);
    }
}
