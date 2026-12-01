//! Rust-native hidden-info-safe NNUE (fast f32 MLP), hybrid beam/expectimax search,
//! and parallel self-play / RCT opening data generation.

use std::collections::HashSet;

use crate::actions::{apply_action, apply_action_with_outcome, generate_actions, ForcedOutcome};
use crate::dice::FastRng;
use crate::planner::{
    best_discard_action, best_initial_road_state, is_deterministic_beam_action, leaf_value_params,
    max_single_tile_prod, node_quality, opening_completion_value_params, own_hand_readiness,
    public_unseen_dev_counts, static_setup_score, turn_transposition_key, LeafParams,
    TERMINAL_WIN_SCORE,
};
use crate::state::{
    tile_has_player_building, Action, ColonistState, Prompt, BRICK, DEV_KNIGHT, DEV_MONOPOLY,
    DEV_ROAD_BUILDING, DEV_VP, DEV_YOP, ORE, SHEEP, WHEAT, WOOD,
};
use crate::topology::{
    number_probability, EDGES, NODE_DEGREE, NODE_EDGES, NODE_TILES, NODE_TILE_COUNT, NO_IDX,
};

pub const NNUE_FEATURES_V1: usize = 96;
pub const NNUE_FEATURES: usize = 132;
const MAX_H1: usize = 256;
const MAX_H2: usize = 128;
const CHANCE_WIN_UTILITY: f32 = 220.0;

#[inline]
fn count_distinct_numbers(state: &ColonistState, p: usize) -> u8 {
    let mut num_mask = 0u16;
    let mut b = state.buildings_mask(p);
    while b != 0 {
        let nid = b.trailing_zeros() as usize;
        b &= b - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            let num = state.tile_number[tid];
            if (2..=12).contains(&num) && num != 7 {
                num_mask |= 1u16 << num;
            }
        }
    }
    num_mask.count_ones() as u8
}

#[inline]
fn expansion_stats(state: &ColonistState, p: usize, prod: &[f32; 5], ports: u8) -> (f32, f32, u8) {
    if state.setts_left[p] == 0 {
        return (0.0, 0.0, 0);
    }
    let zero_nodes = state.reachable_nodes_mask(p);
    let buildable_0 = zero_nodes & state.board_buildable;
    let mut best_0 = 0.0f32;
    let mut num_0 = 0u8;
    let mut m = buildable_0;
    while m != 0 {
        let nid = m.trailing_zeros() as usize;
        m &= m - 1;
        num_0 += 1;
        let q = node_quality(state, nid, prod, ports);
        if q > best_0 {
            best_0 = q;
        }
    }

    let mut best_1 = 0.0f32;
    if state.roads_left[p] > 0 {
        let expand_from = state.road_expandable_nodes(p);
        let occupied = state.roads[0] | state.roads[1];
        let mut one_away = 0u64;
        let mut ef = expand_from;
        while ef != 0 {
            let u = ef.trailing_zeros() as usize;
            ef &= ef - 1;
            let deg = NODE_DEGREE[u] as usize;
            for i in 0..deg {
                let eid = NODE_EDGES[u][i] as usize;
                if ((occupied >> eid) & 1) == 0 {
                    let (a, b) = EDGES[eid];
                    let v = if a as usize == u { b } else { a };
                    one_away |= 1u64 << v;
                }
            }
        }
        let buildable_1 = one_away & state.board_buildable & !buildable_0;
        let mut m1 = buildable_1;
        while m1 != 0 {
            let nid = m1.trailing_zeros() as usize;
            m1 &= m1 - 1;
            let q = node_quality(state, nid, prod, ports);
            if q > best_1 {
                best_1 = q;
            }
        }
    }
    (best_0, best_1, num_0)
}

#[inline]
fn six_eight_prod(state: &ColonistState, p: usize) -> f32 {
    let mut tot = 0.0f32;
    let mut s = state.settlements[p];
    while s != 0 {
        let nid = s.trailing_zeros() as usize;
        s &= s - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            let num = state.tile_number[tid];
            if num == 6 || num == 8 {
                tot += number_probability(num);
            }
        }
    }
    let mut c = state.cities[p];
    while c != 0 {
        let nid = c.trailing_zeros() as usize;
        c &= c - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            let num = state.tile_number[tid];
            if num == 6 || num == 8 {
                tot += 2.0 * number_probability(num);
            }
        }
    }
    tot
}

#[inline]
fn buildable_0_and_1_masks(state: &ColonistState, p: usize) -> (u64, u64) {
    let b0 = state.reachable_nodes_mask(p) & state.board_buildable;
    if state.roads_left[p] == 0 {
        return (b0, 0u64);
    }
    let expand_from = state.road_expandable_nodes(p);
    let occupied = state.roads[0] | state.roads[1];
    let mut one_away = 0u64;
    let mut ef = expand_from;
    while ef != 0 {
        let u = ef.trailing_zeros() as usize;
        ef &= ef - 1;
        let deg = NODE_DEGREE[u] as usize;
        for i in 0..deg {
            let eid = NODE_EDGES[u][i] as usize;
            if ((occupied >> eid) & 1) == 0 {
                let (a, b) = EDGES[eid];
                let v = if a as usize == u { b } else { a };
                one_away |= 1u64 << v;
            }
        }
    }
    (b0, one_away & state.board_buildable & !b0)
}

#[inline]
fn has_road_plow_spot(state: &ColonistState, buildable_0: u64, opp: usize) -> bool {
    let opp_roads = state.roads[opp];
    if opp_roads == 0 || buildable_0 == 0 {
        return false;
    }
    let mut m = buildable_0;
    while m != 0 {
        let nid = m.trailing_zeros() as usize;
        m &= m - 1;
        let deg = NODE_DEGREE[nid] as usize;
        let mut inc = 0u8;
        for i in 0..deg {
            let eid = NODE_EDGES[nid][i] as usize;
            if ((opp_roads >> eid) & 1) != 0 {
                inc += 1;
            }
        }
        if inc >= 2 {
            return true;
        }
    }
    false
}

#[inline]
fn can_afford_with_ports(hand: &[u8; 5], ports: u8, cost: &[u8; 5]) -> bool {
    let base_rate = if (ports & (1u8 << 5)) != 0 { 3u8 } else { 4u8 };
    let mut missing = 0i32;
    let mut trades = 0i32;
    for r in 0..5 {
        let rate = if (ports & (1u8 << r)) != 0 { 2 } else { base_rate };
        if hand[r] < cost[r] {
            missing += (cost[r] - hand[r]) as i32;
        } else {
            trades += ((hand[r] - cost[r]) / rate) as i32;
        }
    }
    trades >= missing
}

/// Extract 96 strictly hidden-information-safe features from viewer `p`'s perspective.
///
/// Guarantees:
/// - NEVER reads `state.hands[opp]` (only public `hand_total(opp)`)
/// - NEVER reads `state.devs_in_hand[opp]` (only public `dev_in_hand_total(opp)`)
/// - NEVER reads `state.actual_vp[opp]` (only public `visible_vp[opp]`)
/// - NEVER reads `state.dev_deck` order (only public `dev_deck_len`)
pub fn extract_features(
    state: &ColonistState,
    p: usize,
    is_end_of_turn: bool,
    cached_p7: Option<f32>,
) -> [f32; NNUE_FEATURES] {
    let mut f = [0.0f32; NNUE_FEATURES];
    let opp = 1 - p;

    let my_vps = state.actual_vp[p] as f32;
    let opp_vps = state.visible_vp[opp] as f32;
    let p7_opp = cached_p7.unwrap_or_else(|| state.dice.seven_probability(opp) as f32);
    let p7_me = state.dice.seven_probability(p) as f32;

    // Block 1: Global & phase (0..10)
    f[0] = my_vps / 15.0;
    f[1] = opp_vps / 15.0;
    f[2] = (my_vps - opp_vps) / 15.0;
    f[3] = my_vps.max(opp_vps) / 15.0;
    f[4] = (state.num_turns.min(120) as f32) / 120.0;
    f[5] = (state.dev_deck_len as f32) / 25.0;
    f[6] = if is_end_of_turn { 1.0 } else { 0.0 };
    f[7] = p7_opp * 3.0;
    f[8] = p7_me * 3.0;
    f[9] = if state.friendly_robber && state.visible_vp[opp] < 2 {
        1.0
    } else {
        0.0
    };

    // Block 2: My board & production engine (10..34)
    let my_eff = state.effective_production(p, true);
    let my_raw = state.effective_production(p, false);
    let mut my_eff_tot = 0.0f32;
    let mut my_raw_tot = 0.0f32;
    let mut my_var = 0u8;
    for r in 0..5 {
        f[10 + r] = my_eff[r] * 2.0;
        f[15 + r] = my_raw[r] * 2.0;
        my_eff_tot += my_eff[r];
        my_raw_tot += my_raw[r];
        if my_eff[r] > 0.0 {
            my_var += 1;
        }
    }
    let my_ports = state.player_ports_mask(p);
    let mut my_2to1_syn = 0.0f32;
    for r in 0..5 {
        if (my_ports & (1u8 << r)) != 0 {
            my_2to1_syn += my_eff[r];
        }
    }
    f[20] = my_eff_tot;
    f[21] = (my_var as f32) / 5.0;
    f[22] = (my_eff[ORE] / 3.0).min(my_eff[WHEAT] / 2.0) * 10.0;
    f[23] = my_eff[ORE].min(my_eff[WHEAT]).min(my_eff[SHEEP]) * 4.0;
    f[24] = my_eff[WOOD].min(my_eff[BRICK]) * 4.0;
    f[25] = my_eff[WOOD]
        .min(my_eff[BRICK])
        .min(my_eff[SHEEP])
        .min(my_eff[WHEAT])
        * 4.0;
    f[26] = max_single_tile_prod(state, p) * 3.0;
    f[27] = (count_distinct_numbers(state, p) as f32) / 10.0;
    f[28] = (5u8.saturating_sub(state.setts_left[p]) as f32) / 5.0;
    f[29] = (4u8.saturating_sub(state.cities_left[p]) as f32) / 4.0;
    f[30] = (state.roads_left[p] as f32) / 15.0;
    f[31] = if (my_ports & (1u8 << 5)) != 0 { 1.0 } else { 0.0 };
    f[32] = my_2to1_syn * 3.0;
    f[33] = (my_raw_tot - my_eff_tot).max(0.0) * 4.0;

    // Block 3: Opponent board & production engine (34..58)
    let opp_eff = state.effective_production(opp, true);
    let opp_raw = state.effective_production(opp, false);
    let mut opp_eff_tot = 0.0f32;
    let mut opp_raw_tot = 0.0f32;
    let mut opp_var = 0u8;
    for r in 0..5 {
        f[34 + r] = opp_eff[r] * 2.0;
        f[39 + r] = opp_raw[r] * 2.0;
        opp_eff_tot += opp_eff[r];
        opp_raw_tot += opp_raw[r];
        if opp_eff[r] > 0.0 {
            opp_var += 1;
        }
    }
    let opp_ports = state.player_ports_mask(opp);
    let mut opp_2to1_syn = 0.0f32;
    for r in 0..5 {
        if (opp_ports & (1u8 << r)) != 0 {
            opp_2to1_syn += opp_eff[r];
        }
    }
    f[44] = opp_eff_tot;
    f[45] = (opp_var as f32) / 5.0;
    f[46] = (opp_eff[ORE] / 3.0).min(opp_eff[WHEAT] / 2.0) * 10.0;
    f[47] = opp_eff[ORE].min(opp_eff[WHEAT]).min(opp_eff[SHEEP]) * 4.0;
    f[48] = opp_eff[WOOD].min(opp_eff[BRICK]) * 4.0;
    f[49] = opp_eff[WOOD]
        .min(opp_eff[BRICK])
        .min(opp_eff[SHEEP])
        .min(opp_eff[WHEAT])
        * 4.0;
    f[50] = max_single_tile_prod(state, opp) * 3.0;
    f[51] = (count_distinct_numbers(state, opp) as f32) / 10.0;
    f[52] = (5u8.saturating_sub(state.setts_left[opp]) as f32) / 5.0;
    f[53] = (4u8.saturating_sub(state.cities_left[opp]) as f32) / 4.0;
    f[54] = (state.roads_left[opp] as f32) / 15.0;
    f[55] = if (opp_ports & (1u8 << 5)) != 0 { 1.0 } else { 0.0 };
    f[56] = opp_2to1_syn * 3.0;
    f[57] = (opp_raw_tot - opp_eff_tot).max(0.0) * 4.0;

    // Block 4: Expansion & map control (58..66)
    let (my_b0, my_b1, my_n0) = expansion_stats(state, p, &my_eff, my_ports);
    let (opp_b0, opp_b1, opp_n0) = expansion_stats(state, opp, &opp_eff, opp_ports);
    f[58] = my_b0 * 2.0;
    f[59] = my_b1 * 2.0;
    f[60] = (my_n0.min(4) as f32) / 4.0;
    f[61] = if my_n0 > 0 && state.setts_left[p] > 0 { 1.0 } else { 0.0 };
    f[62] = opp_b0 * 2.0;
    f[63] = opp_b1 * 2.0;
    f[64] = (opp_n0.min(4) as f32) / 4.0;
    f[65] = if opp_n0 > 0 && state.setts_left[opp] > 0 { 1.0 } else { 0.0 };

    // Block 5: Longest Road & Largest Army races (66..76)
    let my_rl = state.road_len[p];
    let opp_rl = state.road_len[opp];
    let my_has_lr = state.longest_road_holder as usize == p;
    let opp_has_lr = state.longest_road_holder as usize == opp;
    f[66] = (my_rl as f32) / 10.0;
    f[67] = (opp_rl as f32) / 10.0;
    f[68] = if my_has_lr { 1.0 } else { 0.0 };
    f[69] = if opp_has_lr { 1.0 } else { 0.0 };
    if !my_has_lr {
        let target = 5u8.max(opp_rl + 1);
        let needed = target.saturating_sub(my_rl);
        if needed > 0 && needed <= state.roads_left[p] {
            f[70] = 1.0 / (needed as f32);
        }
    }
    if !opp_has_lr {
        let target = 5u8.max(my_rl + 1);
        let needed = target.saturating_sub(opp_rl);
        if needed > 0 && needed <= state.roads_left[opp] {
            f[71] = 1.0 / (needed as f32);
        }
    }
    f[72] = (state.devs_played[p][DEV_KNIGHT] as f32) / 5.0;
    f[73] = (state.devs_played[opp][DEV_KNIGHT] as f32) / 5.0;
    f[74] = if state.largest_army_holder as usize == p { 1.0 } else { 0.0 };
    f[75] = if state.largest_army_holder as usize == opp { 1.0 } else { 0.0 };

    // Block 6: Own exact hand/devs & public opponent counts (76..96)
    let my_hand = &state.hands[p];
    for r in 0..5 {
        f[76 + r] = (my_hand[r] as f32) / 5.0;
    }
    let my_htot = state.hand_total(p);
    let opp_htot = state.hand_total(opp);
    let opp_dtot = state.dev_in_hand_total(opp);
    f[81] = (my_htot as f32) / 10.0;
    f[82] = (my_htot.saturating_sub(state.discard_limit) as f32) / 5.0;
    f[83] = if my_htot > state.discard_limit && !state.is_initial_build {
        ((my_htot / 2) as f32) * p7_opp * 2.0
    } else {
        0.0
    };
    f[84] = own_hand_readiness(state, p, my_ports);
    f[85] = (state.devs_in_hand[p][DEV_KNIGHT] as f32) / 3.0;
    f[86] = (state.devs_in_hand[p][DEV_YOP] as f32) / 2.0;
    f[87] = (state.devs_in_hand[p][DEV_MONOPOLY] as f32) / 2.0;
    f[88] = (state.devs_in_hand[p][DEV_ROAD_BUILDING] as f32) / 2.0;
    f[89] = (state.devs_in_hand[p][DEV_VP] as f32) / 3.0;
    f[90] = (opp_htot as f32) / 10.0;
    f[91] = (opp_dtot as f32) / 4.0;
    f[92] = (opp_htot.saturating_sub(state.discard_limit) as f32) / 5.0;
    f[93] = if !state.is_initial_build
        && state.settlements[p] != 0
        && state.cities_left[p] > 0
        && can_afford_with_ports(my_hand, my_ports, &[0, 0, 0, 2, 3])
    {
        1.0
    } else {
        0.0
    };
    f[94] = if !state.is_initial_build
        && my_n0 > 0
        && state.setts_left[p] > 0
        && can_afford_with_ports(my_hand, my_ports, &[1, 1, 1, 1, 0])
    {
        1.0
    } else {
        0.0
    };
    // Exact public Bayesian expected hidden VPs held by opponent (100% hidden-info-safe!).
    let unseen = public_unseen_dev_counts(state, p);
    let unseen_tot: u16 = unseen.iter().map(|&c| c as u16).sum();
    f[95] = if unseen_tot > 0 && opp_dtot > 0 {
        ((opp_dtot as f32) * (unseen[DEV_VP] as f32) / (unseen_tot as f32)) / 3.0
    } else {
        0.0
    };

    // Block 7 (v2, 96..132): Public belief hand, bank scarcity, exact ports, army/VP urgency,
    // contested spots, road-plow geometry, 6/8 concentration, liquidity, seat tempo.
    for r in 0..5 {
        f[96 + r] = state.belief.expected[opp][r] / 5.0;
        f[101 + r] = (state.bank[r] as f32) / 19.0;
        f[106 + r] = if (my_ports & (1u8 << r)) != 0 { 1.0 } else { 0.0 };
        f[111 + r] = if (opp_ports & (1u8 << r)) != 0 { 1.0 } else { 0.0 };
    }
    let my_has_army = state.largest_army_holder as usize == p;
    let opp_has_army = state.largest_army_holder as usize == opp;
    let my_kp = state.devs_played[p][DEV_KNIGHT];
    let opp_kp = state.devs_played[opp][DEV_KNIGHT];
    if !my_has_army {
        let needed = 3u8.max(opp_kp + 1).saturating_sub(my_kp);
        if needed > 0 {
            f[116] = 1.0 / (needed as f32);
        }
    }
    if !opp_has_army {
        let needed = 3u8.max(my_kp + 1).saturating_sub(opp_kp);
        if needed > 0 {
            f[117] = 1.0 / (needed as f32);
        }
    }
    f[118] = 1.0 / (state.vps_to_win as f32 - my_vps).max(1.0);
    f[119] = 1.0 / (state.vps_to_win as f32 - opp_vps).max(1.0);
    f[120] = if !state.is_initial_build
        && !state.has_played_dev[p]
        && state.devs_in_hand[p][DEV_KNIGHT] > 0
        && state.devs_owned_at_start[p][DEV_KNIGHT]
    {
        1.0
    } else {
        0.0
    };
    f[121] = if !state.is_initial_build
        && state.dev_deck_len > 0
        && can_afford_with_ports(my_hand, my_ports, &[0, 0, 1, 1, 1])
    {
        1.0
    } else {
        0.0
    };
    f[122] = if !state.is_initial_build
        && state.roads_left[p] > 0
        && can_afford_with_ports(my_hand, my_ports, &[1, 1, 0, 0, 0])
    {
        1.0
    } else {
        0.0
    };

    let (my_b0_mask, my_b1_mask) = buildable_0_and_1_masks(state, p);
    let (opp_b0_mask, opp_b1_mask) = buildable_0_and_1_masks(state, opp);
    let contested = (my_b0_mask | my_b1_mask) & (opp_b0_mask | opp_b1_mask);
    f[123] = (contested.count_ones().min(4) as f32) / 4.0;
    let mut best_cont = 0.0f32;
    let mut cm = contested;
    while cm != 0 {
        let nid = cm.trailing_zeros() as usize;
        cm &= cm - 1;
        let q = node_quality(state, nid, &my_eff, my_ports);
        if q > best_cont {
            best_cont = q;
        }
    }
    f[124] = best_cont * 2.0;
    f[125] = if state.setts_left[p] > 0 && has_road_plow_spot(state, my_b0_mask, opp) {
        1.0
    } else {
        0.0
    };
    f[126] = if state.setts_left[opp] > 0 && has_road_plow_spot(state, opp_b0_mask, p) {
        1.0
    } else {
        0.0
    };
    f[127] = six_eight_prod(state, p) / my_raw_tot.max(0.05);
    f[128] = six_eight_prod(state, opp) / opp_raw_tot.max(0.05);

    let base_rate = if (my_ports & (1u8 << 5)) != 0 { 3u8 } else { 4u8 };
    let mut liq = 0u32;
    for r in 0..5 {
        let rate = if (my_ports & (1u8 << r)) != 0 { 2 } else { base_rate };
        liq += (my_hand[r] / rate) as u32;
    }
    f[129] = (liq.min(4) as f32) / 4.0;
    f[130] = if p == 0 { 1.0 } else { 0.0 };
    f[131] = if state.has_played_dev[p] { 1.0 } else { 0.0 };

    f
}

/// Fast zero-allocation f32 2-hidden-layer NNUE MLP with optional linear residual skip.
/// Supports both v1 (`in_dim = 96`) and v2 (`in_dim = 132`) feature prefixes seamlessly!
#[derive(Clone, Debug)]
pub struct NnueNet {
    pub in_dim: usize,
    pub h1: usize,
    pub h2: usize,
    pub w1: Vec<f32>,     // [h1 * in_dim] row-major
    pub b1: Vec<f32>,     // [h1]
    pub w2: Vec<f32>,     // [h2 * h1] row-major
    pub b2: Vec<f32>,     // [h2]
    pub w3: Vec<f32>,     // [h2]
    pub b3: f32,
    pub w_skip: Vec<f32>, // empty or [in_dim]
}

impl NnueNet {
    pub fn new(
        h1: usize,
        h2: usize,
        w1: Vec<f32>,
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
        w3: Vec<f32>,
        b3: f32,
        w_skip: Vec<f32>,
    ) -> Result<Self, String> {
        if h1 == 0 || h1 > MAX_H1 || h2 == 0 || h2 > MAX_H2 {
            return Err(format!("Unsupported NNUE dims h1={h1}, h2={h2}"));
        }
        if b1.len() != h1 {
            return Err("Invalid b1 dimensions".to_string());
        }
        if w1.len() % h1 != 0 {
            return Err("Invalid w1 dimensions (not divisible by h1)".to_string());
        }
        let in_dim = w1.len() / h1;
        if in_dim != NNUE_FEATURES_V1 && in_dim != NNUE_FEATURES {
            return Err(format!(
                "Unsupported NNUE in_dim={in_dim} (expected {NNUE_FEATURES_V1} or {NNUE_FEATURES})"
            ));
        }
        if w2.len() != h2 * h1 || b2.len() != h2 {
            return Err("Invalid w2/b2 dimensions".to_string());
        }
        if w3.len() != h2 {
            return Err("Invalid w3 dimensions".to_string());
        }
        if !w_skip.is_empty() && w_skip.len() != in_dim {
            return Err("Invalid w_skip dimensions".to_string());
        }
        Ok(Self {
            in_dim,
            h1,
            h2,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            w_skip,
        })
    }

    #[inline]
    pub fn eval_logit(&self, x: &[f32]) -> f32 {
        let d = self.in_dim;
        let mut a1 = [0.0f32; MAX_H1];
        for i in 0..self.h1 {
            let row = &self.w1[i * d..(i + 1) * d];
            let mut acc = self.b1[i];
            for j in 0..d {
                acc += row[j] * x[j];
            }
            a1[i] = if acc > 0.0 { acc } else { 0.0 };
        }

        let mut a2 = [0.0f32; MAX_H2];
        for i in 0..self.h2 {
            let row = &self.w2[i * self.h1..(i + 1) * self.h1];
            let mut acc = self.b2[i];
            for j in 0..self.h1 {
                acc += row[j] * a1[j];
            }
            a2[i] = if acc > 0.0 { acc } else { 0.0 };
        }

        let mut out = self.b3;
        for j in 0..self.h2 {
            out += self.w3[j] * a2[j];
        }
        if !self.w_skip.is_empty() {
            for j in 0..d {
                out += self.w_skip[j] * x[j];
            }
        }
        out
    }

    #[inline]
    pub fn eval_state(
        &self,
        state: &ColonistState,
        p: usize,
        is_end_of_turn: bool,
        cached_p7: Option<f32>,
    ) -> f32 {
        let feats = extract_features(state, p, is_end_of_turn, cached_p7);
        self.eval_logit(&feats)
    }

    /// Strictly zero-sum antisymmetric opening evaluation: `0.5 * (f(p) - f(opp))`.
    #[inline]
    pub fn eval_opening_antisym(&self, state: &ColonistState, p: usize) -> f32 {
        let v_me = self.eval_state(state, p, true, None);
        let v_opp = self.eval_state(state, 1 - p, true, None);
        0.5 * (v_me - v_opp)
    }
}

/// Unified evaluator combining SPSA `LeafParams` + optional midgame/opening NNUE ensembles
/// + optional NNUE-powered discard & public-belief expected robber steal!
#[derive(Clone, Copy)]
pub struct HybridEval<'a> {
    pub params: &'a LeafParams,
    pub open_params: &'a LeafParams,
    pub mid_nnues: &'a [NnueNet],
    pub open_nnues: &'a [NnueNet],
    pub spsa_weight: f32,
    pub nnue_weight: f32,
    pub open_spsa_weight: f32,
    pub open_nnue_weight: f32,
    pub use_nnue_discard: bool,
    pub use_belief_robber: bool,
}

impl<'a> HybridEval<'a> {
    #[inline]
    pub fn eval_leaf(
        &self,
        state: &ColonistState,
        p: usize,
        is_end_of_turn: bool,
        cached_p7: Option<f32>,
    ) -> f32 {
        if state.winner != NO_IDX {
            return if state.winner as usize == p {
                TERMINAL_WIN_SCORE
            } else {
                -TERMINAL_WIN_SCORE
            };
        }
        if state.actual_vp[p] >= state.vps_to_win {
            return TERMINAL_WIN_SCORE;
        }
        let mut v = 0.0f32;
        if self.spsa_weight != 0.0 {
            v += self.spsa_weight * leaf_value_params(state, p, is_end_of_turn, cached_p7, self.params);
        }
        if !self.mid_nnues.is_empty() && self.nnue_weight != 0.0 {
            let feats = extract_features(state, p, is_end_of_turn, cached_p7);
            let mut sum = 0.0f32;
            for net in self.mid_nnues {
                sum += net.eval_logit(&feats);
            }
            v += self.nnue_weight * (sum / (self.mid_nnues.len() as f32));
        }
        v
    }

    #[inline]
    pub fn eval_opening_leaf(&self, state: &ColonistState, p: usize) -> f32 {
        let mut v = 0.0f32;
        if self.open_spsa_weight != 0.0 {
            v += self.open_spsa_weight * opening_completion_value_params(state, p, self.open_params);
        }
        if !self.open_nnues.is_empty() && self.open_nnue_weight != 0.0 {
            let f_me = extract_features(state, p, true, None);
            let f_opp = extract_features(state, 1 - p, true, None);
            let mut sum = 0.0f32;
            for net in self.open_nnues {
                sum += 0.5 * (net.eval_logit(&f_me) - net.eval_logit(&f_opp));
            }
            v += self.open_nnue_weight * (sum / (self.open_nnues.len() as f32));
        }
        v
    }

    /// Evaluate moving the robber to `tid` (optionally stealing from `victim`), strictly hidden-info-safe!
    #[inline]
    pub fn eval_robber_move(
        &self,
        state: &ColonistState,
        p: usize,
        tid: u8,
        victim: u8,
        is_end_of_turn: bool,
        cached_p7: Option<f32>,
    ) -> f32 {
        let mut sim = *state;
        sim.robber_tile = tid;
        sim.prompt = Prompt::PlayTurn;
        if victim == NO_IDX || !self.use_belief_robber {
            let mut v = self.eval_leaf(&sim, p, is_end_of_turn, cached_p7);
            if victim != NO_IDX {
                v += 1.35;
            }
            return v;
        }
        let opp = 1 - p;
        let opp_tot = sim.hand_total(opp);
        if opp_tot == 0 {
            return self.eval_leaf(&sim, p, is_end_of_turn, cached_p7);
        }
        // Strictly hidden-info-safe: only update opponent public hand_total & public belief!
        let mut w = sim.belief.expected[opp];
        let wsum: f32 = w.iter().sum();
        if wsum <= 1e-5 {
            w = [0.2; 5];
        } else {
            for r in 0..5 {
                w[r] /= wsum;
            }
        }
        sim.hands[opp] = [opp_tot.saturating_sub(1), 0, 0, 0, 0];
        let scale = ((opp_tot.saturating_sub(1)) as f32) / (opp_tot as f32);
        for r in 0..5 {
            sim.belief.expected[opp][r] *= scale;
        }
        let mut ev = 0.0f32;
        for r in 0..5 {
            if w[r] <= 1e-4 {
                continue;
            }
            let mut s = sim;
            s.hands[p][r] = s.hands[p][r].saturating_add(1);
            ev += w[r] * self.eval_leaf(&s, p, is_end_of_turn, cached_p7);
        }
        ev
    }
}

fn opening_minimax_hybrid(
    state: &ColonistState,
    root_p: usize,
    mut alpha: f32,
    mut beta: f32,
    eval: &HybridEval<'_>,
) -> f32 {
    if !state.is_initial_build {
        return eval.eval_opening_leaf(state, root_p);
    }
    let cur_p = state.current_player as usize;
    let mut actions = Vec::with_capacity(54);
    generate_actions(state, &mut actions);
    if actions.is_empty() {
        return eval.eval_opening_leaf(state, root_p);
    }
    let mut scored: Vec<(f32, Action)> = actions
        .iter()
        .filter_map(|&a| match a {
            Action::BuildSettlement(nid) => {
                Some((static_setup_score(state, cur_p, nid as usize), a))
            }
            _ => None,
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let num_placed = (state.settlements[0] | state.settlements[1]).count_ones();
    let k = match num_placed {
        0 => 8,
        1 => 8,
        2 => 10,
        _ => 12,
    };
    scored.truncate(k);

    let maximizing = cur_p == root_p;
    let mut dummy_rng = FastRng::new(1);
    if maximizing {
        let mut best = -1e9f32;
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let after_road = best_initial_road_state(&nxt, cur_p);
            let v = opening_minimax_hybrid(&after_road, root_p, alpha, beta, eval);
            if v > best {
                best = v;
            }
            if best > alpha {
                alpha = best;
            }
            if beta <= alpha {
                break;
            }
        }
        best
    } else {
        let mut best = 1e9f32;
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let after_road = best_initial_road_state(&nxt, cur_p);
            let v = opening_minimax_hybrid(&after_road, root_p, alpha, beta, eval);
            if v < best {
                best = v;
            }
            if best < beta {
                beta = best;
            }
            if beta <= alpha {
                break;
            }
        }
        best
    }
}

#[inline]
fn eval_buy_dev_hybrid(
    state: &ColonistState,
    p: usize,
    cached_p7: Option<f32>,
    eval: &HybridEval<'_>,
) -> f32 {
    if state.dev_deck_len == 0
        || state.hands[p][SHEEP] == 0
        || state.hands[p][WHEAT] == 0
        || state.hands[p][ORE] == 0
    {
        return -1e9;
    }
    let unseen = public_unseen_dev_counts(state, p);
    let total: u16 = unseen.iter().map(|&c| c as u16).sum();
    if total == 0 {
        return -1e9;
    }
    let mut base = *state;
    base.hands[p][SHEEP] -= 1;
    base.hands[p][WHEAT] -= 1;
    base.hands[p][ORE] -= 1;
    base.bank[SHEEP] += 1;
    base.bank[WHEAT] += 1;
    base.bank[ORE] += 1;
    base.dev_deck_len = base.dev_deck_len.saturating_sub(1);

    let mut ev = 0.0f32;
    let mut dummy_rng = FastRng::new(1);
    for d in 0..5 {
        if unseen[d] == 0 {
            continue;
        }
        let prob = (unseen[d] as f32) / (total as f32);
        let mut s = base;
        s.devs_in_hand[p][d] += 1;
        if d == DEV_VP {
            s.actual_vp[p] += 1;
            if s.actual_vp[p] >= s.vps_to_win {
                ev += prob * CHANCE_WIN_UTILITY;
                continue;
            }
        }
        apply_action(&mut s, Action::EndTurn, &mut dummy_rng);
        ev += prob * eval.eval_leaf(&s, p, true, cached_p7);
    }
    ev
}

/// Collect top-K distinct end-of-turn plans using `HybridEval` (for search, expectimax, or exploration).
pub fn collect_hybrid_top_k_plans(
    state: &ColonistState,
    beam_width: usize,
    max_depth: usize,
    eval: &HybridEval<'_>,
    top_k: usize,
) -> Vec<(f32, Action, ColonistState, bool)> {
    let p = state.current_player as usize;
    let opp = 1 - p;
    let mut actions = Vec::with_capacity(64);
    generate_actions(state, &mut actions);
    if actions.len() <= 1 {
        let a = actions.first().copied().unwrap_or(Action::EndTurn);
        return vec![(0.0, a, *state, true)];
    }

    let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
    let mut dummy_rng = FastRng::new(1);
    let mut candidates: Vec<(f32, Action, ColonistState, bool)> = Vec::with_capacity(24);

    let mut push_cand = |score: f32, first: Action, end_st: ColonistState, is_stoch: bool| {
        for c in candidates.iter_mut() {
            if c.1 == first {
                if score > c.0 {
                    c.0 = score;
                    c.2 = end_st;
                    c.3 = is_stoch;
                }
                return;
            }
        }
        candidates.push((score, first, end_st, is_stoch));
    };

    // Baseline EndTurn
    let mut base_end = *state;
    apply_action(&mut base_end, Action::EndTurn, &mut dummy_rng);
    let base_end_v = eval.eval_leaf(&base_end, p, true, cached_p7);
    push_cand(base_end_v, Action::EndTurn, base_end, false);

    // Immediate stochastic actions
    for &a in &actions {
        match a {
            Action::BuyDevCard => {
                let v = eval_buy_dev_hybrid(state, p, cached_p7, eval);
                push_cand(v, a, *state, true);
            }
            Action::PlayKnight => {
                let mut sim = *state;
                apply_action(&mut sim, a, &mut dummy_rng);
                if sim.winner as usize == p || sim.actual_vp[p] >= sim.vps_to_win {
                    return vec![(TERMINAL_WIN_SCORE, a, sim, true)];
                }
                let mut r_acts = Vec::with_capacity(20);
                generate_actions(&sim, &mut r_acts);
                let mut best_k = -1e9f32;
                let mut best_after = sim;
                for &ra in &r_acts {
                    if let Action::MoveRobber(tid, victim) = ra {
                        let v = eval.eval_robber_move(&sim, p, tid, victim, true, cached_p7);
                        if v > best_k {
                            best_k = v;
                            let mut after = sim;
                            after.robber_tile = tid;
                            after.prompt = Prompt::PlayTurn;
                            best_after = after;
                        }
                    }
                }
                if best_k > -1e8 {
                    push_cand(best_k, a, best_after, true);
                }
            }
            Action::PlayMonopoly(res) => {
                let exp_steal = state.belief.expected[opp][res as usize];
                if exp_steal >= 1.0 {
                    let mut sim = *state;
                    sim.devs_in_hand[p][DEV_MONOPOLY] -= 1;
                    sim.has_played_dev[p] = true;
                    sim.devs_played[p][DEV_MONOPOLY] += 1;
                    let gain = exp_steal.round() as u8;
                    sim.hands[p][res as usize] = sim.hands[p][res as usize].saturating_add(gain);
                    let opp_tot = sim.hand_total(opp);
                    sim.hands[opp] = [opp_tot.saturating_sub(gain), 0, 0, 0, 0];
                    sim.belief.expected[opp][res as usize] = 0.0;
                    let v = eval.eval_leaf(&sim, p, true, cached_p7) + 0.55 * exp_steal;
                    push_cand(v, a, *state, true);
                }
            }
            _ => {}
        }
    }

    // Same-turn deterministic beam search with transposition table
    let mut visited: HashSet<u64> = HashSet::with_capacity(beam_width * max_depth * 6);
    visited.insert(turn_transposition_key(state, p));
    let mut frontier: Vec<(f32, Option<Action>, ColonistState, u8)> =
        Vec::with_capacity(beam_width * 4);
    frontier.push((base_end_v, None, *state, 0u8));
    let mut next_frontier: Vec<(f32, Option<Action>, ColonistState, u8)> =
        Vec::with_capacity(beam_width * 8);
    let mut sub_actions = Vec::with_capacity(64);

    for _depth in 0..max_depth {
        if frontier.is_empty() {
            break;
        }
        next_frontier.clear();
        for &(_, root_opt, ref cur, sold_mask) in &frontier {
            if cur.current_player as usize != p {
                continue;
            }
            generate_actions(cur, &mut sub_actions);
            for &a in &sub_actions {
                if !is_deterministic_beam_action(a) {
                    continue;
                }
                let mut new_sold = sold_mask;
                if let Action::MaritimeTrade(give, _, ask) = a {
                    if (sold_mask & (1u8 << ask)) != 0 {
                        continue;
                    }
                    new_sold |= 1u8 << give;
                }
                let mut nxt = *cur;
                apply_action(&mut nxt, a, &mut dummy_rng);
                let ra = root_opt.unwrap_or(a);
                if nxt.winner as usize == p || nxt.actual_vp[p] >= nxt.vps_to_win {
                    return vec![(TERMINAL_WIN_SCORE, ra, nxt, false)];
                }
                let tkey = turn_transposition_key(&nxt, p);
                if !visited.insert(tkey) {
                    continue;
                }
                if !nxt.is_road_building {
                    let mut after_end = nxt;
                    apply_action(&mut after_end, Action::EndTurn, &mut dummy_rng);
                    let end_v = eval.eval_leaf(&after_end, p, true, cached_p7);
                    push_cand(end_v, ra, after_end, false);

                    if nxt.dev_deck_len > 0
                        && nxt.hands[p][SHEEP] >= 1
                        && nxt.hands[p][WHEAT] >= 1
                        && nxt.hands[p][ORE] >= 1
                    {
                        let bv = eval_buy_dev_hybrid(&nxt, p, cached_p7, eval);
                        push_cand(bv, ra, nxt, true);
                    }
                    let rank_v = if nxt.hand_total(p) <= nxt.discard_limit {
                        end_v
                    } else {
                        eval.eval_leaf(&nxt, p, false, cached_p7)
                    };
                    next_frontier.push((rank_v, Some(ra), nxt, new_sold));
                } else {
                    let rank_v = eval.eval_leaf(&nxt, p, false, cached_p7) + 4.0;
                    next_frontier.push((rank_v, Some(ra), nxt, new_sold));
                }
            }
        }
        next_frontier.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        next_frontier.truncate(beam_width);
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    candidates.truncate(top_k);
    candidates
}

/// Choose the best action for `state` using `HybridEval` (opening minimax + midgame beam).
pub fn choose_hybrid_action(
    state: &ColonistState,
    beam_width: usize,
    max_depth: usize,
    eval: &HybridEval<'_>,
) -> Action {
    let mut actions = Vec::with_capacity(64);
    generate_actions(state, &mut actions);
    if actions.len() <= 1 {
        return actions.first().copied().unwrap_or(Action::EndTurn);
    }

    let p = state.current_player as usize;
    let opp = 1 - p;

    match state.prompt {
        Prompt::BuildInitialSettlement => {
            let mut scored: Vec<(f32, Action)> = actions
                .iter()
                .filter_map(|&a| match a {
                    Action::BuildSettlement(nid) => {
                        Some((static_setup_score(state, p, nid as usize), a))
                    }
                    _ => None,
                })
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let num_placed = (state.settlements[0] | state.settlements[1]).count_ones();
            let k = match num_placed {
                0 => 10,
                1 => 10,
                2 => 12,
                _ => 14,
            };
            scored.truncate(k);
            let mut best_a = scored[0].1;
            let mut best_v = -1e9f32;
            let mut alpha = -1e9f32;
            let mut dummy_rng = FastRng::new(1);
            for (_, a) in scored {
                let mut nxt = *state;
                apply_action(&mut nxt, a, &mut dummy_rng);
                let after_road = best_initial_road_state(&nxt, p);
                let v = opening_minimax_hybrid(&after_road, p, alpha, 1e9, eval);
                if v > best_v {
                    best_v = v;
                    best_a = a;
                }
                if best_v > alpha {
                    alpha = best_v;
                }
            }
            best_a
        }
        Prompt::BuildInitialRoad => {
            let mut best_a = actions[0];
            let mut best_v = -1e9f32;
            let mut dummy_rng = FastRng::new(1);
            for &a in &actions {
                let mut nxt = *state;
                apply_action(&mut nxt, a, &mut dummy_rng);
                let v = if !nxt.is_initial_build {
                    eval.eval_opening_leaf(&nxt, p)
                } else {
                    opening_minimax_hybrid(&nxt, p, -1e9, 1e9, eval)
                };
                if v > best_v {
                    best_v = v;
                    best_a = a;
                }
            }
            best_a
        }
        Prompt::Discard => {
            if !eval.use_nnue_discard {
                best_discard_action(state, p, &actions)
            } else {
                let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
                let mut best_a = actions[0];
                let mut best_v = -1e9f32;
                let mut dummy_rng = FastRng::new(1);
                for &a in &actions {
                    let mut sim = *state;
                    apply_action(&mut sim, a, &mut dummy_rng);
                    let v = eval.eval_leaf(&sim, p, false, cached_p7);
                    if v > best_v {
                        best_v = v;
                        best_a = a;
                    }
                }
                best_a
            }
        }
        Prompt::MoveRobber => {
            let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
            let mut best_a = actions[0];
            let mut best_v = -1e9f32;
            for &a in &actions {
                if let Action::MoveRobber(tid, victim) = a {
                    let v = eval.eval_robber_move(state, p, tid, victim, false, cached_p7);
                    if v > best_v {
                        best_v = v;
                        best_a = a;
                    }
                }
            }
            best_a
        }
        Prompt::PlayTurn => {
            if !state.has_rolled[p] {
                if actions.contains(&Action::PlayKnight) {
                    let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
                    let base_v = eval.eval_leaf(state, p, false, cached_p7);
                    let mut sim = *state;
                    let mut dummy_rng = FastRng::new(1);
                    apply_action(&mut sim, Action::PlayKnight, &mut dummy_rng);
                    if sim.winner as usize == p || sim.actual_vp[p] >= sim.vps_to_win {
                        return Action::PlayKnight;
                    }
                    let mut r_acts = Vec::with_capacity(20);
                    generate_actions(&sim, &mut r_acts);
                    let mut best_k = -1e9f32;
                    for &ra in &r_acts {
                        if let Action::MoveRobber(tid, victim) = ra {
                            let v = eval.eval_robber_move(&sim, p, tid, victim, false, cached_p7);
                            if v > best_k {
                                best_k = v;
                            }
                        }
                    }
                    // Pre-roll knight is great when robber sits on our tiles or wins army.
                    let rob_hits_me = tile_has_player_building(state, state.robber_tile as usize, p);
                    let thresh = if rob_hits_me { 0.0 } else { 0.8 };
                    if best_k > base_v + thresh {
                        return Action::PlayKnight;
                    }
                }
                return Action::Roll;
            }
            let cands = collect_hybrid_top_k_plans(state, beam_width, max_depth, eval, 1);
            cands.first().map(|c| c.1).unwrap_or(Action::EndTurn)
        }
    }
}

/// Strictly hidden-info-safe deterministic belief-rounded opponent state for 2-ply expectimax.
fn public_belief_state_for_expectimax(state: &ColonistState, viewer: usize) -> ColonistState {
    let mut sim = *state;
    let opp = 1 - viewer;
    let opp_total = sim.hand_total(opp);
    let mut opp_hand = [0u8; 5];
    if opp_total > 0 {
        let mut weights = sim.belief.expected[opp];
        let sum_w: f32 = weights.iter().sum();
        if sum_w <= 1e-6 {
            weights = [1.0; 5];
        }
        let mut rem = opp_total as i32;
        for r in 0..5 {
            let c = (weights[r].round() as i32).max(0).min(rem);
            opp_hand[r] = c as u8;
            rem -= c;
        }
        while rem > 0 {
            let best = (0..5)
                .max_by(|&a, &b| weights[a].partial_cmp(&weights[b]).unwrap())
                .unwrap();
            opp_hand[best] += 1;
            rem -= 1;
        }
    }
    sim.hands[opp] = opp_hand;
    // Zero out opponent's secret dev-card identities so expectimax NEVER peeks at them!
    let opp_dtot = sim.dev_in_hand_total(opp);
    sim.devs_in_hand[opp] = [0; 5];
    sim.devs_in_hand[opp][DEV_KNIGHT] = opp_dtot;
    sim.actual_vp[opp] = sim.visible_vp[opp];
    sim
}

/// Exact 11-dice 2-ply expectimax over opponent's next turn using `HybridEval`.
fn exact_opponent_expectimax_hybrid(
    end_of_my_turn: &ColonistState,
    viewer: usize,
    eval: &HybridEval<'_>,
    opp_beam: usize,
    opp_depth: usize,
) -> f32 {
    let opp = 1 - viewer;
    let base_sim = public_belief_state_for_expectimax(end_of_my_turn, viewer);
    let weights = base_sim.dice.weights_for_player(opp);
    let wsum: f64 = weights.iter().sum();
    let mut probs = [0.0f32; 11];
    if wsum > 0.0 {
        for i in 0..11 {
            probs[i] = (weights[i] / wsum) as f32;
        }
    }
    let mut ev = 0.0f32;
    let mut dummy_rng = FastRng::new(777);

    for idx in 0..11 {
        let prob = probs[idx] as f32;
        if prob <= 1e-6 {
            continue;
        }
        let roll = (idx + 2) as u8;
        let mut st = base_sim;
        apply_action_with_outcome(
            &mut st,
            Action::Roll,
            &mut dummy_rng,
            ForcedOutcome {
                roll_total: Some(roll),
                ..Default::default()
            },
        );
        // Resolve discards & robber deterministically.
        let mut guard = 0u8;
        while st.winner == NO_IDX && st.prompt != Prompt::PlayTurn && guard < 12 {
            let act = choose_hybrid_action(&st, opp_beam, opp_depth, eval);
            apply_action(&mut st, act, &mut dummy_rng);
            guard += 1;
        }
        // Let opponent play their deterministic turn (up to 4 actions) via fast beam.
        let mut opp_steps = 0u8;
        while st.winner == NO_IDX
            && st.current_player as usize == opp
            && st.prompt == Prompt::PlayTurn
            && opp_steps < 4
        {
            let act = choose_hybrid_action(&st, opp_beam, opp_depth, eval);
            if matches!(
                act,
                Action::EndTurn | Action::BuyDevCard | Action::PlayKnight | Action::PlayMonopoly(_)
            ) {
                if act == Action::EndTurn {
                    apply_action(&mut st, Action::EndTurn, &mut dummy_rng);
                }
                break;
            }
            apply_action(&mut st, act, &mut dummy_rng);
            opp_steps += 1;
        }
        // Evaluate resulting state from `viewer`'s perspective (viewer is about to roll!).
        let v = eval.eval_leaf(&st, viewer, false, None);
        ev += prob * v;
    }
    ev
}

/// Hybrid Beam + Selective Exact 11-Dice 2-Ply Expectimax on close top-K post-roll decisions.
pub fn choose_hybrid_expectimax_action(
    state: &ColonistState,
    beam_width: usize,
    max_depth: usize,
    eval: &HybridEval<'_>,
    top_k: usize,
    close_margin: f32,
    opp_beam: usize,
    opp_depth: usize,
    exp_blend: f32,
) -> Action {
    if state.prompt != Prompt::PlayTurn || !state.has_rolled[state.current_player as usize] || top_k <= 1 {
        return choose_hybrid_action(state, beam_width, max_depth, eval);
    }
    let p = state.current_player as usize;
    let cands = collect_hybrid_top_k_plans(state, beam_width, max_depth, eval, top_k);
    if cands.len() <= 1 || cands[0].0 >= TERMINAL_WIN_SCORE * 0.5 {
        return cands.first().map(|c| c.1).unwrap_or(Action::EndTurn);
    }
    if cands[0].0 - cands[1].0 > close_margin {
        return cands[0].1;
    }

    let mut best_a = cands[0].1;
    let mut best_score = -1e9f32;
    for &(static_v, first_a, ref end_st, is_stoch) in &cands {
        if cands[0].0 - static_v > close_margin {
            continue;
        }
        let score = if is_stoch {
            static_v
        } else {
            let exp_v = exact_opponent_expectimax_hybrid(end_st, p, eval, opp_beam, opp_depth);
            (1.0 - exp_blend) * static_v + exp_blend * exp_v
        };
        if score > best_score {
            best_score = score;
            best_a = first_a;
        }
    }
    best_a
}

/// Sampled training rows from one game.
pub struct GameSamples {
    pub features: Vec<f32>,
    pub y_win: Vec<f32>,
    pub y_vp_diff: Vec<f32>,
    pub game_ids: Vec<u32>,
    pub turns: Vec<u16>,
}

/// Play one self-play game with light RCT opening + midgame exploration and sample decorrelated
/// end-of-turn midgame positions from both seats' perspectives!
pub fn collect_one_selfplay_game(
    seed: u64,
    game_id: u32,
    eval: &HybridEval<'_>,
    beam_width: usize,
    max_depth: usize,
    open_eps: f32,
    mid_eps: f32,
    samples_per_game: usize,
) -> GameSamples {
    let mut st = ColonistState::new(seed);
    let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(17));
    let mut exp_rng = FastRng::new(seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493));

    // Store candidate (features, viewer, turn) at end of each player's turn.
    let mut raw: Vec<([f32; NNUE_FEATURES], usize, u16)> = Vec::with_capacity(96);
    let mut ticks = 0u32;

    while st.winner == NO_IDX && ticks < 2500 {
        let p = st.current_player as usize;
        let a = if st.prompt == Prompt::BuildInitialSettlement && (exp_rng.next_f64() as f32) < open_eps {
            let mut acts = Vec::with_capacity(54);
            generate_actions(&st, &mut acts);
            let mut scored: Vec<(f32, Action)> = acts
                .iter()
                .filter_map(|&act| match act {
                    Action::BuildSettlement(nid) => Some((static_setup_score(&st, p, nid as usize), act)),
                    _ => None,
                })
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let k = scored.len().min(6);
            if k > 0 {
                scored[exp_rng.gen_range(k)].1
            } else {
                choose_hybrid_action(&st, beam_width, max_depth, eval)
            }
        } else if st.prompt == Prompt::PlayTurn
            && st.has_rolled[p]
            && (exp_rng.next_f64() as f32) < mid_eps
        {
            let cands = collect_hybrid_top_k_plans(&st, beam_width, max_depth, eval, 3);
            if cands.len() > 1 && cands[0].0 < TERMINAL_WIN_SCORE * 0.5 {
                cands[exp_rng.gen_range(cands.len())].1
            } else {
                cands.first().map(|c| c.1).unwrap_or(Action::EndTurn)
            }
        } else {
            choose_hybrid_action(&st, beam_width, max_depth, eval)
        };

        let was_end_turn = a == Action::EndTurn && !st.is_initial_build;
        apply_action(&mut st, a, &mut rng);
        ticks += 1;

        if was_end_turn && st.winner == NO_IDX && st.num_turns >= 2 {
            // Record strictly hidden-info-safe features from BOTH the player who just ended turn
            // (`is_end_of_turn = true`) AND the player about to roll (`is_end_of_turn = false`).
            let f_prev = extract_features(&st, p, true, None);
            raw.push((f_prev, p, st.num_turns));
            let f_next = extract_features(&st, 1 - p, false, None);
            raw.push((f_next, 1 - p, st.num_turns));
        }
    }

    let mut out = GameSamples {
        features: Vec::new(),
        y_win: Vec::new(),
        y_vp_diff: Vec::new(),
        game_ids: Vec::new(),
        turns: Vec::new(),
    };
    if st.winner == NO_IDX || raw.is_empty() {
        return out;
    }

    // Subsample evenly with random offset so consecutive turns are decorrelated!
    let n = raw.len();
    let take = samples_per_game.min(n);
    out.features.reserve(take * NNUE_FEATURES);
    out.y_win.reserve(take);
    out.y_vp_diff.reserve(take);
    out.game_ids.reserve(take);
    out.turns.reserve(take);

    let step = (n as f32) / (take as f32);
    let offset = (exp_rng.next_f64() as f32) * step;
    for i in 0..take {
        let idx = (((i as f32) * step + offset) as usize).min(n - 1);
        let (feats, viewer, turn) = &raw[idx];
        let win = if st.winner as usize == *viewer { 1.0f32 } else { 0.0f32 };
        let vp_diff = ((st.actual_vp[*viewer] as i32) - (st.actual_vp[1 - *viewer] as i32)) as f32 / 15.0;
        out.features.extend_from_slice(feats);
        out.y_win.push(win);
        out.y_vp_diff.push(vp_diff);
        out.game_ids.push(game_id);
        out.turns.push(*turn);
    }
    out
}

/// Play one RCT opening game (randomized top-K initial placements, deterministic `eval` midgame)
/// and record post-setup features for both seats!
pub fn collect_one_opening_rct_game(
    seed: u64,
    game_id: u32,
    eval: &HybridEval<'_>,
    beam_width: usize,
    max_depth: usize,
    top_k_open: usize,
) -> GameSamples {
    let mut st = ColonistState::new(seed);
    let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(19));
    let mut exp_rng = FastRng::new(seed.wrapping_mul(11400714819323198485).wrapping_add(13));
    let mut f0_opt: Option<[f32; NNUE_FEATURES]> = None;
    let mut f1_opt: Option<[f32; NNUE_FEATURES]> = None;
    let mut ticks = 0u32;

    while st.winner == NO_IDX && ticks < 2500 {
        let p = st.current_player as usize;
        let a = if st.prompt == Prompt::BuildInitialSettlement {
            let mut acts = Vec::with_capacity(54);
            generate_actions(&st, &mut acts);
            let mut scored: Vec<(f32, Action)> = acts
                .iter()
                .filter_map(|&act| match act {
                    Action::BuildSettlement(nid) => Some((static_setup_score(&st, p, nid as usize), act)),
                    _ => None,
                })
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let k = scored.len().min(top_k_open.max(1));
            scored[exp_rng.gen_range(k)].1
        } else {
            choose_hybrid_action(&st, beam_width, max_depth, eval)
        };
        let was_init = st.is_initial_build;
        apply_action(&mut st, a, &mut rng);
        ticks += 1;
        if was_init && !st.is_initial_build {
            f0_opt = Some(extract_features(&st, 0, true, None));
            f1_opt = Some(extract_features(&st, 1, true, None));
        }
    }

    let mut out = GameSamples {
        features: Vec::new(),
        y_win: Vec::new(),
        y_vp_diff: Vec::new(),
        game_ids: Vec::new(),
        turns: Vec::new(),
    };
    if st.winner == NO_IDX {
        return out;
    }
    if let (Some(f0), Some(f1)) = (f0_opt, f1_opt) {
        let w0 = if st.winner == 0 { 1.0f32 } else { 0.0f32 };
        let vd0 = ((st.actual_vp[0] as i32) - (st.actual_vp[1] as i32)) as f32 / 15.0;
        out.features.extend_from_slice(&f0);
        out.y_win.push(w0);
        out.y_vp_diff.push(vd0);
        out.game_ids.push(game_id);
        out.turns.push(0);

        out.features.extend_from_slice(&f1);
        out.y_win.push(1.0 - w0);
        out.y_vp_diff.push(-vd0);
        out.game_ids.push(game_id);
        out.turns.push(0);
    }
    out
}

/// Play one mirrored pair comparing `cand` vs `opp` (optionally with 2-ply expectimax on `cand`).
pub fn play_hybrid_pair(
    seed: u64,
    cand: &HybridEval<'_>,
    opp: &HybridEval<'_>,
    beam_width: usize,
    max_depth: usize,
    cand_exp_topk: usize,
    cand_exp_margin: f32,
    cand_exp_blend: f32,
) -> (u8, u8, i32, i32) {
    let play_one = |cand_seat: usize| -> (u8, i32) {
        let mut st = ColonistState::new(seed);
        let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(1));
        let mut ticks = 0u32;
        while st.winner == NO_IDX && ticks < 2500 {
            let a = if st.current_player as usize == cand_seat {
                if cand_exp_topk > 1 {
                    choose_hybrid_expectimax_action(
                        &st,
                        beam_width,
                        max_depth,
                        cand,
                        cand_exp_topk,
                        cand_exp_margin,
                        4,
                        2,
                        cand_exp_blend,
                    )
                } else {
                    choose_hybrid_action(&st, beam_width, max_depth, cand)
                }
            } else {
                choose_hybrid_action(&st, beam_width, max_depth, opp)
            };
            apply_action(&mut st, a, &mut rng);
            ticks += 1;
        }
        let win = if st.winner as usize == cand_seat { 1 } else { 0 };
        let vp_diff = (st.actual_vp[cand_seat] as i32) - (st.actual_vp[1 - cand_seat] as i32);
        (win, vp_diff)
    };
    let (w0, vp0) = play_one(0);
    let (w1, vp1) = play_one(1);
    (w0, w1, vp0, vp1)
}
