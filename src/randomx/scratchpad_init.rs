use crate::crypto::aes::fill_aes_1rx4;
use crate::vm::scratchpad::Scratchpad;

/// Inicializa los 2 MiB del scratchpad RandomX V1.
pub fn initialize_scratchpad_v1(
    seed: &[u8; 64],
    scratchpad: &mut Scratchpad,
) -> Result<(), String> {
    let mut aes_state = *seed;

    fill_aes_1rx4(&mut aes_state, scratchpad.as_bytes_mut()).map_err(|error| error.to_string())
}

/// Inicializa el scratchpad y devuelve el estado AES final,
/// que RandomX utiliza como semilla del primer programa.
pub fn initialize_scratchpad_with_state_v1(
    seed: &[u8; 64],
    scratchpad: &mut Scratchpad,
) -> Result<[u8; 64], String> {
    let mut aes_state = *seed;

    fill_aes_1rx4(&mut aes_state, scratchpad.as_bytes_mut()).map_err(|error| error.to_string())?;

    Ok(aes_state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratchpad_initialization_is_deterministic() {
        let seed = [0x42u8; 64];

        let mut first = Scratchpad::new();
        let mut second = Scratchpad::new();

        initialize_scratchpad_v1(&seed, &mut first).unwrap();
        initialize_scratchpad_v1(&seed, &mut second).unwrap();

        assert_eq!(first.as_bytes(), second.as_bytes());
        assert!(first.as_bytes().iter().any(|&byte| byte != 0));
    }

    #[test]
    fn different_seeds_change_scratchpad() {
        let mut first = Scratchpad::new();
        let mut second = Scratchpad::new();

        initialize_scratchpad_v1(&[0u8; 64], &mut first).unwrap();
        initialize_scratchpad_v1(&[1u8; 64], &mut second).unwrap();

        assert_ne!(&first.as_bytes()[..256], &second.as_bytes()[..256]);
    }
}
