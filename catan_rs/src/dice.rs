//! Fast, allocation-free RNG and exact Colonist-style balanced dice deck.

/// Fast deterministic SplitMix64 + XorShift64* PRNG (Copy, 8 bytes).
#[derive(Clone, Copy, Debug)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    #[inline]
    pub fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        s ^= s >> 31;
        if s == 0 {
            s = 0xDEAD_BEEF_CAFE_BABE;
        }
        Self { state: s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform f64 in [0.0, 1.0).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform usize in 0..bound (bound > 0).
    #[inline]
    pub fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Exact Copy port of `catanatron.models.dice_controller_balanced.DiceControllerBalanced`
/// for 2-player Colonist 1v1.
#[derive(Clone, Copy, Debug)]
pub struct BalancedDice {
    /// Remaining count of physical 2-die outcomes for totals 2..=12 (indices 0..11).
    pub counts: [u8; 11],
    pub cards_left: u8,
    /// Recently rolled count per total 2..=12 within the last 5 rolls (signed to match Python reshuffle).
    pub recent_counts: [i16; 11],
    /// Fixed-size FIFO queue of up to 5 recent totals (stored as index 0..10).
    pub recent_ring: [u8; 5],
    pub recent_len: u8,
    /// Seven streak tracker: player 0, 1, or 255 (none).
    pub streak_player: u8,
    pub streak_count: u8,
    /// Total sevens rolled by each player + whether each player has been initialized.
    pub sevens_by_player: [u16; 2],
    pub player_seen: [bool; 2],
}

const STANDARD_COUNTS: [u8; 11] = [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1];
const MIN_CARDS_BEFORE_RESHUFFLE: u8 = 13;
const PROB_REDUCTION_RECENT: f64 = 0.34;
const PROB_REDUCTION_SEVEN_STREAK: f64 = 0.4;

impl BalancedDice {
    pub fn new() -> Self {
        Self {
            counts: STANDARD_COUNTS,
            cards_left: 36,
            recent_counts: [0; 11],
            recent_ring: [0; 5],
            recent_len: 0,
            streak_player: 255,
            streak_count: 0,
            sevens_by_player: [0, 0],
            player_seen: [false, false],
        }
    }

    #[inline]
    pub fn reshuffle(&mut self) {
        self.counts = STANDARD_COUNTS;
        self.cards_left = 36;
        self.recent_counts = [0; 11];
        // Note: matches Python reshuffle_weighted_dice_deck which clears recently_rolled_count
        // while keeping recent_rolls list untouched; if recent_rolls later pops, guard underflow.
    }

    /// Compute exact conditional probability weights for totals 2..=12 for `player`.
    pub fn weights_for_player(&self, player: usize) -> [f64; 11] {
        let mut counts = self.counts;
        let mut cards_left = self.cards_left;
        let mut recent_counts = self.recent_counts;
        if cards_left < MIN_CARDS_BEFORE_RESHUFFLE {
            counts = STANDARD_COUNTS;
            cards_left = 36;
            recent_counts = [0; 11];
        }
        let mut seen = self.player_seen;
        seen[player] = true;
        let num_seen = (seen[0] as u32) + (seen[1] as u32);

        let mut w = [0.0f64; 11];
        let denom = cards_left as f64;
        for i in 0..11 {
            if cards_left > 0 {
                let base = (counts[i] as f64) / denom;
                let mult = 1.0 - (recent_counts[i] as f64) * PROB_REDUCTION_RECENT;
                let adj = base * mult;
                w[i] = if adj > 0.0 { adj } else { 0.0 };
            }
        }

        // Seven adjustment (index 5 = total 7).
        let streak_sign = if self.streak_player as usize == player {
            -1.0
        } else {
            1.0
        };
        let streak_adj = PROB_REDUCTION_SEVEN_STREAK * (self.streak_count as f64) * streak_sign;

        let total_sevens = (self.sevens_by_player[0] as u32) + (self.sevens_by_player[1] as u32);
        let imbalance_adj = if total_sevens < num_seen || num_seen == 0 {
            1.0
        } else {
            let pct = (self.sevens_by_player[player] as f64) / (total_sevens as f64);
            let ideal = 1.0 / (num_seen as f64);
            1.0 + (ideal - pct) / ideal
        };

        let seven_mult = (imbalance_adj + streak_adj).clamp(0.0, 2.0);
        w[5] *= seven_mult;
        w
    }

    /// Exact conditional probability of rolling a 7 next for `player`.
    #[inline]
    pub fn seven_probability(&self, player: usize) -> f64 {
        let w = self.weights_for_player(player);
        let sum: f64 = w.iter().sum();
        if sum <= 0.0 {
            1.0 / 6.0
        } else {
            (w[5] / sum).clamp(0.0, 1.0)
        }
    }

    /// Draw a dice total (2..=12) using the exact balanced-dice update rule.
    pub fn throw_dice(&mut self, player: usize, rng: &mut FastRng) -> u8 {
        self.player_seen[player] = true;
        if self.cards_left < MIN_CARDS_BEFORE_RESHUFFLE {
            self.reshuffle();
        }
        let w = self.weights_for_player(player);
        let total_w: f64 = w.iter().sum();
        if total_w <= 0.0 {
            return 7;
        }
        let mut target = rng.next_f64() * total_w;
        let mut chosen_idx = 5usize;
        for i in 0..11 {
            if target <= w[i] && self.counts[i] > 0 {
                chosen_idx = i;
                break;
            }
            target -= w[i];
        }
        if self.counts[chosen_idx] == 0 {
            // Fallback to any remaining bucket.
            for i in 0..11 {
                if self.counts[i] > 0 {
                    chosen_idx = i;
                    break;
                }
            }
        }
        self.record_roll(chosen_idx, player);
        (chosen_idx as u8) + 2
    }

    /// Record a specific observed dice total (2..=12) — used for replay/sync parity.
    pub fn record_observed_total(&mut self, total: u8, player: usize) {
        self.player_seen[player] = true;
        if self.cards_left < MIN_CARDS_BEFORE_RESHUFFLE {
            self.reshuffle();
        }
        let idx = (total.saturating_sub(2)).min(10) as usize;
        self.record_roll(idx, player);
    }

    fn record_roll(&mut self, idx: usize, player: usize) {
        if self.counts[idx] > 0 {
            self.counts[idx] -= 1;
            self.cards_left -= 1;
        }
        self.recent_counts[idx] += 1;
        if self.recent_len < 5 {
            self.recent_ring[self.recent_len as usize] = idx as u8;
            self.recent_len += 1;
        } else {
            let old_idx = self.recent_ring[0] as usize;
            for k in 0..4 {
                self.recent_ring[k] = self.recent_ring[k + 1];
            }
            self.recent_ring[4] = idx as u8;
            self.recent_counts[old_idx] -= 1;
        }
        if idx == 5 {
            self.sevens_by_player[player] += 1;
            if self.streak_player as usize == player {
                self.streak_count = self.streak_count.saturating_add(1);
            } else {
                self.streak_player = player as u8;
                self.streak_count = 1;
            }
        }
    }
}
