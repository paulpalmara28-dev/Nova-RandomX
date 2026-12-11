pub const CYCLE_MAP_SIZE: usize = 174;

pub const P0: u8 = 1;
pub const P1: u8 = 2;
pub const P5: u8 = 4;

pub const P01: u8 = P0 | P1;
pub const P05: u8 = P0 | P5;
pub const P015: u8 = P0 | P1 | P5;

#[derive(Clone, Copy, Debug)]
pub struct MacroOp {
    pub latency: usize,
    pub uop1: u8,
    pub uop2: u8,
    pub dependent: bool,
}

pub struct Scheduler {
    ports: [[u8; 3]; CYCLE_MAP_SIZE],
}

impl Scheduler {
    pub fn new() -> Self {
        Self {
            ports: [[0; 3]; CYCLE_MAP_SIZE],
        }
    }

    pub fn schedule_uop(&mut self, uop: u8, start_cycle: usize, commit: bool) -> Option<usize> {
        for cycle in start_cycle..CYCLE_MAP_SIZE {
            for (mask, port_index) in [(P5, 2usize), (P0, 0usize), (P1, 1usize)] {
                if uop & mask != 0 && self.ports[cycle][port_index] == 0 {
                    if commit {
                        self.ports[cycle][port_index] = uop;
                    }

                    return Some(cycle);
                }
            }
        }

        None
    }

    pub fn schedule_mop(
        &mut self,
        mop: MacroOp,
        cycle: usize,
        dep_cycle: usize,
        commit: bool,
    ) -> Option<usize> {
        let start = if mop.dependent {
            cycle.max(dep_cycle)
        } else {
            cycle
        };

        if mop.uop1 == 0 {
            return Some(start);
        }

        if mop.uop2 == 0 {
            return self.schedule_uop(mop.uop1, start, commit);
        }

        for candidate in start..CYCLE_MAP_SIZE {
            let first = self.schedule_uop(mop.uop1, candidate, false);

            let second = self.schedule_uop(mop.uop2, candidate, false);

            if first == Some(candidate) && second == Some(candidate) {
                if commit {
                    self.schedule_uop(mop.uop1, candidate, true);

                    self.schedule_uop(mop.uop2, candidate, true);
                }

                return Some(candidate);
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_p5_then_p0_then_p1() {
        let mut scheduler = Scheduler::new();

        assert_eq!(scheduler.schedule_uop(P015, 0, true), Some(0));

        assert_eq!(scheduler.schedule_uop(P015, 0, true), Some(0));

        assert_eq!(scheduler.schedule_uop(P015, 0, true), Some(0));

        assert_eq!(scheduler.ports[0], [P015, P015, P015]);
    }

    #[test]
    fn occupied_ports_advance_cycle() {
        let mut scheduler = Scheduler::new();

        scheduler.schedule_uop(P1, 0, true);

        assert_eq!(scheduler.schedule_uop(P1, 0, true), Some(1));
    }

    #[test]
    fn eliminated_operation_uses_no_port() {
        let mut scheduler = Scheduler::new();

        let mop = MacroOp {
            latency: 0,
            uop1: 0,
            uop2: 0,
            dependent: false,
        };

        assert_eq!(scheduler.schedule_mop(mop, 5, 0, true), Some(5));

        assert_eq!(scheduler.ports[5], [0; 3]);
    }

    #[test]
    fn dependent_operation_waits() {
        let mut scheduler = Scheduler::new();

        let mop = MacroOp {
            latency: 3,
            uop1: P1,
            uop2: 0,
            dependent: true,
        };

        assert_eq!(scheduler.schedule_mop(mop, 2, 7, true), Some(7));
    }

    #[test]
    fn dual_uop_uses_two_ports() {
        let mut scheduler = Scheduler::new();

        let mop = MacroOp {
            latency: 4,
            uop1: P1,
            uop2: P5,
            dependent: false,
        };

        assert_eq!(scheduler.schedule_mop(mop, 0, 0, true), Some(0));

        assert_eq!(scheduler.ports[0][1], P1);
        assert_eq!(scheduler.ports[0][2], P5);
    }

    #[test]
    fn preview_does_not_modify_ports() {
        let mut scheduler = Scheduler::new();

        let mop = MacroOp {
            latency: 1,
            uop1: P015,
            uop2: 0,
            dependent: false,
        };

        scheduler.schedule_mop(mop, 0, 0, false);

        assert_eq!(scheduler.ports[0], [0; 3]);
    }
}
