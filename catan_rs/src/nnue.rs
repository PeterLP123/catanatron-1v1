//! Rust-native hidden-info-safe NNUE (SIMD-accelerated f32 MLP with ReLU / SCReLU and optional
//! smooth 3-stage phase-gated output heads), hybrid beam/expectimax search, and parallel
//! self-play / RCT opening data generation.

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
    DEV_ROAD_BUILDING, DEV_VP, DEV_YOP, ORE, PORT_3TO1, SHEEP, WHEAT, WOOD,
};
use crate::topology::{
    number_probability, EDGES, NODE_DEGREE, NODE_EDGES, NODE_TILES, NODE_TILE_COUNT, NO_IDX,
    NUM_TILES,
};

pub const NNUE_FEATURES_V1: usize = 96;
pub const NNUE_FEATURES_V2: usize = 132;
pub const NNUE_FEATURES_V3: usize = 176;
pub const NNUE_FEATURES: usize = 224;
const MAX_IN_PAD: usize = (NNUE_FEATURES + 7) & !7; // 224
const MAX_H1: usize = 768;
const MAX_H2: usize = 384;
const CHANCE_WIN_UTILITY: f32 = 220.0;

pub const ACT_RELU: u8 = 0;
pub const ACT_SCRELU: u8 = 1;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
fn dot_f32_padded(a: &[f32], b: &[f32], n_pad: usize) -> f32 {
    use std::arch::x86_64::*;
    debug_assert!(n_pad % 8 == 0 && a.len() >= n_pad && b.len() >= n_pad);
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n_pad {
            let va0 = _mm256_loadu_ps(pa.add(i));
            let vb0 = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            let va1 = _mm256_loadu_ps(pa.add(i + 8));
            let vb1 = _mm256_loadu_ps(pb.add(i + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
            i += 16;
        }
        if i < n_pad {
            let va = _mm256_loadu_ps(pa.add(i));
            let vb = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        let sum = _mm256_add_ps(acc0, acc1);
        let hi = _mm256_extractf128_ps(sum, 1);
        let lo = _mm256_castps256_ps128(sum);
        let v = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(v);
        let s = _mm_add_ps(v, shuf);
        let shuf2 = _mm_movehl_ps(shuf, s);
        _mm_cvtss_f32(_mm_add_ss(s, shuf2))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_f32_padded(a: &[f32], b: &[f32], n_pad: usize) -> f32 {
    use std::arch::aarch64::*;
    debug_assert!(n_pad % 8 == 0 && a.len() >= n_pad && b.len() >= n_pad);
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n_pad {
            let va0 = vld1q_f32(pa.add(i));
            let vb0 = vld1q_f32(pb.add(i));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            let va1 = vld1q_f32(pa.add(i + 4));
            let vb1 = vld1q_f32(pb.add(i + 4));
            acc1 = vfmaq_f32(acc1, va1, vb1);
            i += 8;
        }
        vaddvq_f32(vaddq_f32(acc0, acc1))
    }
}

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"),
    target_arch = "aarch64"
)))]
#[inline(always)]
fn dot_f32_padded(a: &[f32], b: &[f32], n_pad: usize) -> f32 {
    debug_assert!(n_pad % 8 == 0 && a.len() >= n_pad && b.len() >= n_pad);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n_pad {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline(always)]
pub fn phase_weights_from_max_vp_norm(max_vp_norm: f32) -> (f32, f32, f32) {
    let mvp = max_vp_norm * 15.0;
    if mvp <= 4.0 {
        (1.0, 0.0, 0.0)
    } else if mvp <= 9.0 {
        let t = (mvp - 4.0) * 0.2;
        (1.0 - t, t, 0.0)
    } else if mvp <= 13.5 {
        let t = (mvp - 9.0) * (1.0 / 4.5);
        (0.0, 1.0 - t, t)
    } else {
        (0.0, 0.0, 1.0)
    }
}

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
fn buildable_0_and_1_masks(state: &ColonistState, p: usize) -> (u64, u64, u64, u8) {
    let b0 = state.reachable_nodes_mask(p) & state.board_buildable;
    if state.roads_left[p] == 0 {
        return (b0, 0u64, 0u64, 0);
    }
    let expand_from = state.road_expandable_nodes(p);
    let occupied = state.roads[0] | state.roads[1];
    let mut one_away = 0u64;
    let mut open_edges = 0u8;
    let mut ef = expand_from;
    while ef != 0 {
        let u = ef.trailing_zeros() as usize;
        ef &= ef - 1;
        let deg = NODE_DEGREE[u] as usize;
        for i in 0..deg {
            let eid = NODE_EDGES[u][i] as usize;
            if ((occupied >> eid) & 1) == 0 {
                open_edges = open_edges.saturating_add(1);
                let (a, b) = EDGES[eid];
                let v = if a as usize == u { b } else { a };
                one_away |= 1u64 << v;
            }
        }
    }
    let b1 = one_away & state.board_buildable & !b0;
    (b0, b1, one_away, open_edges)
}

#[inline]
fn best_2road_sett_quality(
    state: &ColonistState,
    p: usize,
    one_away: u64,
    b0: u64,
    b1: u64,
    prod: &[f32; 5],
    ports: u8,
) -> f32 {
    if state.setts_left[p] == 0 || state.roads_left[p] < 2 || one_away == 0 {
        return 0.0;
    }
    let opp = 1 - p;
    let opp_b = state.buildings_mask(opp);
    let occupied = state.roads[0] | state.roads[1];
    let mut two_away = 0u64;
    let mut m = one_away & !opp_b;
    while m != 0 {
        let u = m.trailing_zeros() as usize;
        m &= m - 1;
        let deg = NODE_DEGREE[u] as usize;
        for i in 0..deg {
            let eid = NODE_EDGES[u][i] as usize;
            if ((occupied >> eid) & 1) == 0 {
                let (a, b) = EDGES[eid];
                let v = if a as usize == u { b } else { a };
                two_away |= 1u64 << v;
            }
        }
    }
    let b2 = two_away & state.board_buildable & !(b0 | b1);
    let mut best = 0.0f32;
    let mut mb = b2;
    while mb != 0 {
        let nid = mb.trailing_zeros() as usize;
        mb &= mb - 1;
        let q = node_quality(state, nid, prod, ports);
        if q > best {
            best = q;
        }
    }
    best
}

#[inline]
fn expansion_stats_from_masks(
    state: &ColonistState,
    p: usize,
    prod: &[f32; 5],
    ports: u8,
    b0: u64,
    b1: u64,
) -> (f32, f32, u8) {
    if state.setts_left[p] == 0 {
        return (0.0, 0.0, 0);
    }
    let mut best_0 = 0.0f32;
    let mut num_0 = 0u8;
    let mut m = b0;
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
    let mut m1 = b1;
    while m1 != 0 {
        let nid = m1.trailing_zeros() as usize;
        m1 &= m1 - 1;
        let q = node_quality(state, nid, prod, ports);
        if q > best_1 {
            best_1 = q;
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
fn has_road_plow_spot(state: &ColonistState, buildable_mask: u64, opp: usize) -> bool {
    let opp_roads = state.roads[opp];
    if opp_roads == 0 || buildable_mask == 0 {
        return false;
    }
    let mut m = buildable_mask;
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

#[inline]
fn cards_needed_with_ports(hand: &[u8; 5], ports: u8, cost: &[u8; 5]) -> f32 {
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
    (missing - trades).max(0) as f32
}

#[inline]
fn best_two_city_upgrades_and_ows(state: &ColonistState, p: usize) -> (f32, f32, f32) {
    if state.cities_left[p] == 0 || state.settlements[p] == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut best1 = 0.0f32;
    let mut best2 = 0.0f32;
    let mut best_ows = 0.0f32;
    let mut s = state.settlements[p];
    while s != 0 {
        let nid = s.trailing_zeros() as usize;
        s &= s - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        let mut gain = 0.0f32;
        let mut ows_gain = 0.0f32;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            let res = state.tile_resource[tid];
            if res < 5 && tid as u8 != state.robber_tile {
                let pr = number_probability(state.tile_number[tid]);
                gain += pr;
                if res as usize == ORE || res as usize == WHEAT || res as usize == SHEEP {
                    ows_gain += pr;
                }
            }
        }
        if gain > best1 {
            best2 = best1;
            best1 = gain;
        } else if gain > best2 {
            best2 = gain;
        }
        if ows_gain > best_ows {
            best_ows = ows_gain;
        }
    }
    if state.cities_left[p] <= 1 {
        best2 = 0.0;
    }
    (best1, best2, best_ows)
}

#[inline]
fn best_port_value_in_mask(
    state: &ColonistState,
    mask: u64,
    eff: &[f32; 5],
    eff_tot: f32,
    owned_ports: u8,
) -> f32 {
    let mut best = 0.0f32;
    let mut m = mask;
    while m != 0 {
        let nid = m.trailing_zeros() as usize;
        m &= m - 1;
        let pr = state.node_port[nid];
        if pr != NO_IDX && (owned_ports & (1u8 << pr)) == 0 {
            let v = if pr == PORT_3TO1 {
                0.06 + 0.12 * eff_tot
            } else {
                0.03 + 0.65 * eff[pr as usize]
            };
            if v > best {
                best = v;
            }
        }
    }
    best
}

#[inline]
fn next_roll_expected_prod(state: &ColonistState, p: usize, dice_probs: &[f32; 11]) -> f32 {
    let mut tot = 0.0f32;
    let mut s = state.settlements[p];
    while s != 0 {
        let nid = s.trailing_zeros() as usize;
        s &= s - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            if state.tile_resource[tid] < 5 && tid as u8 != state.robber_tile {
                let num = state.tile_number[tid];
                if (2..=12).contains(&num) && num != 7 {
                    tot += dice_probs[(num - 2) as usize];
                }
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
            if state.tile_resource[tid] < 5 && tid as u8 != state.robber_tile {
                let num = state.tile_number[tid];
                if (2..=12).contains(&num) && num != 7 {
                    tot += 2.0 * dice_probs[(num - 2) as usize];
                }
            }
        }
    }
    tot
}

#[inline]
fn prod_variance_and_max_payout(state: &ColonistState, p: usize) -> (f32, f32) {
    let mut cards_on_num = [0u8; 13];
    let mut s = state.settlements[p];
    while s != 0 {
        let nid = s.trailing_zeros() as usize;
        s &= s - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            if state.tile_resource[tid] < 5 && tid as u8 != state.robber_tile {
                let num = state.tile_number[tid] as usize;
                if (2..=12).contains(&num) && num != 7 {
                    cards_on_num[num] = cards_on_num[num].saturating_add(1);
                }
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
            if state.tile_resource[tid] < 5 && tid as u8 != state.robber_tile {
                let num = state.tile_number[tid] as usize;
                if (2..=12).contains(&num) && num != 7 {
                    cards_on_num[num] = cards_on_num[num].saturating_add(2);
                }
            }
        }
    }
    let mut var = 0.0f32;
    let mut mx = 0u8;
    for num in 2..=12usize {
        if num == 7 {
            continue;
        }
        let k = cards_on_num[num];
        if k > mx {
            mx = k;
        }
        if k > 0 {
            let kf = k as f32;
            var += number_probability(num as u8) * kf * kf;
        }
    }
    (var, mx as f32)
}

#[inline]
fn best_exclusive_robber_target_prod(state: &ColonistState, attacker: usize, victim: usize) -> f32 {
    let mut tile_v = [0.0f32; NUM_TILES];
    let mut s = state.settlements[victim];
    while s != 0 {
        let nid = s.trailing_zeros() as usize;
        s &= s - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            if state.tile_resource[tid] < 5 {
                tile_v[tid] += number_probability(state.tile_number[tid]);
            }
        }
    }
    let mut c = state.cities[victim];
    while c != 0 {
        let nid = c.trailing_zeros() as usize;
        c &= c - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            if state.tile_resource[tid] < 5 {
                tile_v[tid] += 2.0 * number_probability(state.tile_number[tid]);
            }
        }
    }
    let mut best = 0.0f32;
    for (tid, &val) in tile_v.iter().enumerate() {
        if val > best
            && tid as u8 != state.robber_tile
            && !tile_has_player_building(state, tid, attacker)
        {
            best = val;
        }
    }
    best
}

/// Extract up to 224 strictly hidden-information-safe features from viewer `p`'s perspective.
///
/// Prefix layout is 100% backwards-compatible:
/// - `0..96`:    v1 features
/// - `96..132`:  v2 features
/// - `132..176`: v3 features
/// - `176..224`: v4 features (dice variance/clumping, city OWS profile, 2-road expansion,
///               road-lock tips, 1-road plow threat, port-adjusted trade power, opponent public
///               dev-card Bayesian expectations & monopoly danger, permanent vs fragile VP &
///               turns-to-win tempo race, robber tactical vulnerability & balanced dice cycle)
pub fn extract_features_dim(
    state: &ColonistState,
    p: usize,
    is_end_of_turn: bool,
    cached_p7: Option<f32>,
    need_dim: usize,
) -> [f32; NNUE_FEATURES] {
    let mut f = [0.0f32; NNUE_FEATURES];
    let opp = 1 - p;

    let my_vps = state.actual_vp[p] as f32;
    let opp_vps = state.visible_vp[opp] as f32;

    let (p7_opp, p7_me, probs_opp, probs_me) = if need_dim > NNUE_FEATURES_V2 {
        let wo = state.dice.weights_for_player(opp);
        let so: f64 = wo.iter().sum();
        let mut po = [0.0f32; 11];
        let p7o = if so > 0.0 {
            let inv = 1.0 / so;
            for i in 0..11 {
                po[i] = (wo[i] * inv) as f32;
            }
            po[5].clamp(0.0, 1.0)
        } else {
            1.0 / 6.0
        };
        let wm = state.dice.weights_for_player(p);
        let sm: f64 = wm.iter().sum();
        let mut pm = [0.0f32; 11];
        let p7m = if sm > 0.0 {
            let inv = 1.0 / sm;
            for i in 0..11 {
                pm[i] = (wm[i] * inv) as f32;
            }
            pm[5].clamp(0.0, 1.0)
        } else {
            1.0 / 6.0
        };
        (cached_p7.unwrap_or(p7o), p7m, po, pm)
    } else {
        let p7o = cached_p7.unwrap_or_else(|| state.dice.seven_probability(opp) as f32);
        let p7m = state.dice.seven_probability(p) as f32;
        (p7o, p7m, [0.0; 11], [0.0; 11])
    };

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
    let (my_b0_mask, my_b1_mask, my_one_away, my_open_tips) = buildable_0_and_1_masks(state, p);
    let (opp_b0_mask, opp_b1_mask, opp_one_away, opp_open_tips) =
        buildable_0_and_1_masks(state, opp);
    let (my_b0, my_b1, my_n0) =
        expansion_stats_from_masks(state, p, &my_eff, my_ports, my_b0_mask, my_b1_mask);
    let (opp_b0, opp_b1, opp_n0) =
        expansion_stats_from_masks(state, opp, &opp_eff, opp_ports, opp_b0_mask, opp_b1_mask);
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
    let my_lr_needed = if !my_has_lr {
        5u8.max(opp_rl + 1).saturating_sub(my_rl)
    } else {
        0
    };
    if my_lr_needed > 0 && my_lr_needed <= state.roads_left[p] {
        f[70] = 1.0 / (my_lr_needed as f32);
    }
    if !opp_has_lr {
        let target = 5u8.max(my_rl + 1);
        let needed = target.saturating_sub(opp_rl);
        if needed > 0 && needed <= state.roads_left[opp] {
            f[71] = 1.0 / (needed as f32);
        }
    }
    let my_kp = state.devs_played[p][DEV_KNIGHT];
    let opp_kp = state.devs_played[opp][DEV_KNIGHT];
    f[72] = (my_kp as f32) / 5.0;
    f[73] = (opp_kp as f32) / 5.0;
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
    let unseen = public_unseen_dev_counts(state, p);
    let unseen_tot: u16 = unseen.iter().map(|&c| c as u16).sum();
    f[95] = if unseen_tot > 0 && opp_dtot > 0 {
        ((opp_dtot as f32) * (unseen[DEV_VP] as f32) / (unseen_tot as f32)) / 3.0
    } else {
        0.0
    };

    if need_dim <= NNUE_FEATURES_V1 {
        return f;
    }

    // Block 7 (v2, 96..132)
    let mut max_opp_belief = 0.0f32;
    for r in 0..5 {
        let be = state.belief.expected[opp][r];
        if be > max_opp_belief {
            max_opp_belief = be;
        }
        f[96 + r] = be / 5.0;
        f[101 + r] = (state.bank[r] as f32) / 19.0;
        f[106 + r] = if (my_ports & (1u8 << r)) != 0 { 1.0 } else { 0.0 };
        f[111 + r] = if (opp_ports & (1u8 << r)) != 0 { 1.0 } else { 0.0 };
    }
    let my_has_army = state.largest_army_holder as usize == p;
    let opp_has_army = state.largest_army_holder as usize == opp;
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
    let can_play_dev = !state.is_initial_build && !state.has_played_dev[p];
    let playable_knight = can_play_dev
        && state.devs_in_hand[p][DEV_KNIGHT] > 0
        && state.devs_owned_at_start[p][DEV_KNIGHT];
    f[120] = if playable_knight { 1.0 } else { 0.0 };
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

    if need_dim <= NNUE_FEATURES_V2 {
        return f;
    }

    // Block 8 (v3, 132..176)
    let mut board_prod = [0.0f32; 5];
    for tid in 0..NUM_TILES {
        let res = state.tile_resource[tid];
        if res < 5 {
            board_prod[res as usize] += number_probability(state.tile_number[tid]);
        }
    }
    for r in 0..5 {
        let bp = board_prod[r];
        let denom = bp.max(0.05);
        f[132 + r] = bp * 0.5;
        f[137 + r] = (my_eff[r] / denom).min(3.0);
        f[142 + r] = (opp_eff[r] / denom).min(3.0);
        let my_rob_r = (my_raw[r] - my_eff[r]).max(0.0);
        let opp_rob_r = (opp_raw[r] - opp_eff[r]).max(0.0);
        f[147 + r] = (my_rob_r - opp_rob_r) * 4.0;
    }

    let (my_cu1, my_cu2, my_cu_ows) = best_two_city_upgrades_and_ows(state, p);
    let (opp_cu1, opp_cu2, opp_cu_ows) = best_two_city_upgrades_and_ows(state, opp);
    f[152] = my_cu1 * 2.0;
    f[153] = my_cu2 * 2.0;
    f[154] = opp_cu1 * 2.0;
    f[155] = opp_cu2 * 2.0;

    f[156] = next_roll_expected_prod(state, p, &probs_opp);
    f[157] = next_roll_expected_prod(state, opp, &probs_opp);
    f[158] = next_roll_expected_prod(state, p, &probs_me);
    f[159] = next_roll_expected_prod(state, opp, &probs_me);

    if state.setts_left[p] > 0 {
        f[160] = best_port_value_in_mask(state, my_b0_mask, &my_eff, my_eff_tot, my_ports) * 2.0;
        f[161] = best_port_value_in_mask(state, my_b1_mask, &my_eff, my_eff_tot, my_ports) * 2.0;
    }
    if state.setts_left[opp] > 0 {
        f[162] =
            best_port_value_in_mask(state, opp_b0_mask, &opp_eff, opp_eff_tot, opp_ports) * 2.0;
        f[163] =
            best_port_value_in_mask(state, opp_b1_mask, &opp_eff, opp_eff_tot, opp_ports) * 2.0;
    }

    f[164] = if state.settlements[p] != 0 && state.cities_left[p] > 0 {
        cards_needed_with_ports(my_hand, my_ports, &[0, 0, 0, 2, 3]) / 5.0
    } else {
        1.0
    };
    f[165] = if my_n0 > 0 && state.setts_left[p] > 0 {
        cards_needed_with_ports(my_hand, my_ports, &[1, 1, 1, 1, 0]) / 5.0
    } else {
        1.0
    };
    f[166] = if state.dev_deck_len > 0 {
        cards_needed_with_ports(my_hand, my_ports, &[0, 0, 1, 1, 1]) / 3.0
    } else {
        1.0
    };
    f[167] = if state.roads_left[p] > 0 {
        cards_needed_with_ports(my_hand, my_ports, &[1, 1, 0, 0, 0]) / 2.0
    } else {
        1.0
    };

    f[168] = if can_play_dev
        && state.devs_in_hand[p][DEV_YOP] > 0
        && state.devs_owned_at_start[p][DEV_YOP]
    {
        1.0
    } else {
        0.0
    };
    let playable_mono = can_play_dev
        && state.devs_in_hand[p][DEV_MONOPOLY] > 0
        && state.devs_owned_at_start[p][DEV_MONOPOLY];
    f[169] = if playable_mono {
        max_opp_belief / 4.0
    } else {
        0.0
    };
    let playable_rb = can_play_dev
        && state.devs_in_hand[p][DEV_ROAD_BUILDING] > 0
        && state.devs_owned_at_start[p][DEV_ROAD_BUILDING]
        && state.roads_left[p] > 0;
    f[170] = if playable_rb { 1.0 } else { 0.0 };
    f[171] = max_opp_belief / 5.0;

    f[172] = ((my_rl as f32) - (opp_rl as f32)) / 6.0;
    f[173] = ((my_kp as f32) - (opp_kp as f32)) / 4.0;
    f[174] = if state.setts_left[p] > 0 {
        (((my_b0_mask | my_b1_mask).count_ones().min(6)) as f32) / 6.0
    } else {
        0.0
    };
    f[175] = if state.setts_left[opp] > 0 {
        (((opp_b0_mask | opp_b1_mask).count_ones().min(6)) as f32) / 6.0
    } else {
        0.0
    };

    if need_dim <= NNUE_FEATURES_V3 {
        return f;
    }

    // Block 9 (v4, 176..224): Grandmaster strategic, port-trade, Bayesian dev, tempo & robber features.
    let (my_pvar, my_max_roll) = prod_variance_and_max_payout(state, p);
    let (opp_pvar, opp_max_roll) = prod_variance_and_max_payout(state, opp);
    f[176] = my_pvar * 0.5;
    f[177] = opp_pvar * 0.5;
    f[178] = my_max_roll / 5.0;
    f[179] = opp_max_roll / 5.0;
    f[180] = my_cu_ows * 3.0;
    f[181] = opp_cu_ows * 3.0;

    f[182] =
        best_2road_sett_quality(state, p, my_one_away, my_b0_mask, my_b1_mask, &my_eff, my_ports)
            * 2.0;
    f[183] = best_2road_sett_quality(
        state,
        opp,
        opp_one_away,
        opp_b0_mask,
        opp_b1_mask,
        &opp_eff,
        opp_ports,
    ) * 2.0;
    f[184] = (my_open_tips.min(6) as f32) / 6.0;
    f[185] = (opp_open_tips.min(6) as f32) / 6.0;
    f[186] = if state.setts_left[p] > 0 && has_road_plow_spot(state, my_b1_mask, opp) {
        1.0
    } else {
        0.0
    };
    f[187] = if state.setts_left[opp] > 0 && has_road_plow_spot(state, opp_b1_mask, p) {
        1.0
    } else {
        0.0
    };
    f[188] = (my_ports.count_ones().min(4) as f32) / 4.0;
    f[189] = (opp_ports.count_ones().min(4) as f32) / 4.0;

    // Port-adjusted trade-equivalent effective production (190..198)
    let port_trade_stats = |eff: &[f32; 5], ports: u8| -> (f32, f32, f32, f32) {
        let br = if (ports & (1u8 << 5)) != 0 { 3.0f32 } else { 4.0f32 };
        let mut tot_tp = 0.0f32;
        let mut max_tp = 0.0f32;
        for r in 0..5 {
            let rate = if (ports & (1u8 << r)) != 0 { 2.0f32 } else { br };
            let tp = eff[r] / rate;
            tot_tp += tp;
            if tp > max_tp {
                max_tp = tp;
            }
        }
        let adj_city = ((eff[ORE] + 0.5 * tot_tp) / 3.0).min((eff[WHEAT] + 0.5 * tot_tp) / 2.0) * 10.0;
        let adj_ows = (eff[ORE].min(eff[WHEAT]).min(eff[SHEEP]) + 0.35 * tot_tp) * 4.0;
        (tot_tp * 3.0, max_tp * 4.0, adj_city, adj_ows)
    };
    let (m_tp, m_mtp, m_ac, m_ao) = port_trade_stats(&my_eff, my_ports);
    let (o_tp, o_mtp, o_ac, o_ao) = port_trade_stats(&opp_eff, opp_ports);
    f[190] = m_tp;
    f[191] = m_mtp;
    f[192] = m_ac;
    f[193] = m_ao;
    f[194] = o_tp;
    f[195] = o_mtp;
    f[196] = o_ac;
    f[197] = o_ao;

    // Exact public opponent dev-card Bayesian expectations & Monopoly exposure (198..204)
    let opp_exp_mono = if unseen_tot > 0 && opp_dtot > 0 {
        let scale = (opp_dtot as f32) / (unseen_tot as f32);
        f[198] = ((unseen[DEV_KNIGHT] as f32) * scale) / 3.0;
        let em = (unseen[DEV_MONOPOLY] as f32) * scale;
        f[199] = em;
        f[200] = (unseen[DEV_ROAD_BUILDING] as f32) * scale;
        f[201] = (unseen[DEV_YOP] as f32) * scale;
        em
    } else {
        0.0
    };
    let my_max_res = my_hand.iter().copied().max().unwrap_or(0) as f32;
    f[202] = my_max_res / 6.0;
    f[203] = (my_max_res / 5.0) * opp_exp_mono;

    // Endgame permanence, swing risk & tempo race (204..214)
    let my_bonus_vp = (if my_has_lr { 2.0 } else { 0.0 }) + (if my_has_army { 2.0 } else { 0.0 });
    let opp_bonus_vp =
        (if opp_has_lr { 2.0 } else { 0.0 }) + (if opp_has_army { 2.0 } else { 0.0 });
    f[204] = (my_vps - my_bonus_vp).max(0.0) / 15.0;
    f[205] = (opp_vps - opp_bonus_vp).max(0.0) / 15.0;
    f[206] = my_bonus_vp / 4.0;
    f[207] = opp_bonus_vp / 4.0;

    let my_roads_affordable = my_hand[WOOD].min(my_hand[BRICK])
        + if playable_rb { 2 } else { 0 };
    f[208] = if !state.is_initial_build
        && my_lr_needed > 0
        && my_lr_needed <= state.roads_left[p]
        && my_roads_affordable >= my_lr_needed
    {
        1.0
    } else {
        0.0
    };
    f[209] = if !my_has_army && playable_knight && my_kp + 1 >= 3u8.max(opp_kp + 1) {
        1.0
    } else {
        0.0
    };
    f[210] = ((state.setts_left[p] + state.cities_left[p]) as f32) / 9.0;
    f[211] = ((state.setts_left[opp] + state.cities_left[opp]) as f32) / 9.0;
    let my_rem_vp = (state.vps_to_win as f32 - my_vps).max(1.0);
    let opp_rem_vp = (state.vps_to_win as f32 - opp_vps).max(1.0);
    f[212] = (opp_rem_vp / my_rem_vp).min(4.0) / 4.0;
    f[213] = ((my_eff_tot / my_rem_vp) - (opp_eff_tot / opp_rem_vp)).clamp(-0.5, 0.5) * 4.0;

    // Robber tactical context & balanced dice cycle (214..224)
    f[214] = if my_raw[WHEAT] > 0.0 && my_eff[WHEAT] <= 1e-6 { 1.0 } else { 0.0 };
    f[215] = if my_raw[ORE] > 0.0 && my_eff[ORE] <= 1e-6 { 1.0 } else { 0.0 };
    f[216] = if opp_raw[WHEAT] > 0.0 && opp_eff[WHEAT] <= 1e-6 { 1.0 } else { 0.0 };
    f[217] = if opp_raw[ORE] > 0.0 && opp_eff[ORE] <= 1e-6 { 1.0 } else { 0.0 };
    let rt = state.robber_tile as usize;
    f[218] = if tile_has_player_building(state, rt, p) && tile_has_player_building(state, rt, opp) {
        1.0
    } else {
        0.0
    };
    f[219] = best_exclusive_robber_target_prod(state, p, opp) * 3.0;
    f[220] = best_exclusive_robber_target_prod(state, opp, p) * 3.0;
    f[221] = if opp_htot > 0 { 1.0 } else { 0.0 };
    f[222] = (state.num_turns as f32).ln_1p() / 5.0;
    f[223] = (state.dice.cards_left as f32) / 36.0;

    f
}

#[inline]
pub fn extract_features(
    state: &ColonistState,
    p: usize,
    is_end_of_turn: bool,
    cached_p7: Option<f32>,
) -> [f32; NNUE_FEATURES] {
    extract_features_dim(state, p, is_end_of_turn, cached_p7, NNUE_FEATURES)
}

/// Fast SIMD-accelerated f32 2-hidden-layer NNUE MLP with optional linear residual skip
/// and optional smooth 3-stage phase-gated output heads (`num_heads = 1` or `3`).
/// Supports v1 (96), v2 (132), v3 (176), and v4 (224) feature prefixes seamlessly!
#[derive(Clone, Debug)]
pub struct NnueNet {
    pub in_dim: usize,
    pub in_pad: usize,
    pub h1: usize,
    pub h1_pad: usize,
    pub h2: usize,
    pub h2_pad: usize,
    pub activation: u8,
    pub num_heads: usize,
    pub w1: Vec<f32>,     // [h1 * in_pad]
    pub b1: Vec<f32>,     // [h1]
    pub w2: Vec<f32>,     // [h2 * h1_pad]
    pub b2: Vec<f32>,     // [h2]
    pub w3: Vec<f32>,     // [num_heads * h2_pad]
    pub b3: [f32; 3],     // b3[0..num_heads]
    pub w_skip: Vec<f32>, // empty or [in_pad]
}

impl NnueNet {
    #[allow(clippy::too_many_arguments)]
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
        activation: u8,
        b3_phases: Option<Vec<f32>>,
    ) -> Result<Self, String> {
        if h1 == 0 || h1 > MAX_H1 || h2 == 0 || h2 > MAX_H2 {
            return Err(format!("Unsupported NNUE dims h1={h1}, h2={h2}"));
        }
        if activation > ACT_SCRELU {
            return Err(format!("Unsupported NNUE activation={activation}"));
        }
        if b1.len() != h1 {
            return Err("Invalid b1 dimensions".to_string());
        }
        if w1.len() % h1 != 0 {
            return Err("Invalid w1 dimensions (not divisible by h1)".to_string());
        }
        let in_dim = w1.len() / h1;
        if in_dim != NNUE_FEATURES_V1
            && in_dim != NNUE_FEATURES_V2
            && in_dim != NNUE_FEATURES_V3
            && in_dim != NNUE_FEATURES
        {
            return Err(format!(
                "Unsupported NNUE in_dim={in_dim} (expected 96, 132, 176, or 224)"
            ));
        }
        if w2.len() != h2 * h1 || b2.len() != h2 {
            return Err("Invalid w2/b2 dimensions".to_string());
        }
        let (num_heads, b3_arr) = if w3.len() == h2 {
            (1usize, [b3, 0.0, 0.0])
        } else if w3.len() == 3 * h2 {
            let bp = b3_phases.ok_or_else(|| {
                "3-head phase-gated NNUE requires b3_phases of length 3".to_string()
            })?;
            if bp.len() != 3 {
                return Err("b3_phases must have length 3".to_string());
            }
            (3usize, [bp[0], bp[1], bp[2]])
        } else {
            return Err(format!(
                "Invalid w3 dimensions: got {}, expected {} or {}",
                w3.len(),
                h2,
                3 * h2
            ));
        };
        if !w_skip.is_empty() && w_skip.len() != in_dim {
            return Err("Invalid w_skip dimensions".to_string());
        }

        let in_pad = (in_dim + 7) & !7;
        let h1_pad = (h1 + 7) & !7;
        let h2_pad = (h2 + 7) & !7;

        let mut w1_p = vec![0.0f32; h1 * in_pad];
        for i in 0..h1 {
            w1_p[i * in_pad..i * in_pad + in_dim]
                .copy_from_slice(&w1[i * in_dim..(i + 1) * in_dim]);
        }
        let mut w2_p = vec![0.0f32; h2 * h1_pad];
        for i in 0..h2 {
            w2_p[i * h1_pad..i * h1_pad + h1].copy_from_slice(&w2[i * h1..(i + 1) * h1]);
        }
        let mut w3_p = vec![0.0f32; num_heads * h2_pad];
        for k in 0..num_heads {
            w3_p[k * h2_pad..k * h2_pad + h2].copy_from_slice(&w3[k * h2..(k + 1) * h2]);
        }

        let w_skip_p = if w_skip.is_empty() {
            Vec::new()
        } else {
            let mut ws = vec![0.0f32; in_pad];
            ws[..in_dim].copy_from_slice(&w_skip);
            ws
        };

        Ok(Self {
            in_dim,
            in_pad,
            h1,
            h1_pad,
            h2,
            h2_pad,
            activation,
            num_heads,
            w1: w1_p,
            b1,
            w2: w2_p,
            b2,
            w3: w3_p,
            b3: b3_arr,
            w_skip: w_skip_p,
        })
    }

    #[inline(always)]
    fn activate(x: f32, act: u8) -> f32 {
        if act == ACT_SCRELU {
            let c = x.clamp(0.0, 1.0);
            c * c
        } else if x > 0.0 {
            x
        } else {
            0.0
        }
    }

    #[inline]
    pub fn eval_logit(&self, x: &[f32]) -> f32 {
        let mut x_buf = [0.0f32; MAX_IN_PAD];
        let x_slice: &[f32] = if self.in_dim == self.in_pad && x.len() >= self.in_pad {
            x
        } else {
            x_buf[..self.in_dim].copy_from_slice(&x[..self.in_dim]);
            &x_buf
        };

        let in_pad = self.in_pad;
        let act = self.activation;
        let mut a1 = [0.0f32; MAX_H1];
        for i in 0..self.h1 {
            let row = &self.w1[i * in_pad..(i + 1) * in_pad];
            let acc = self.b1[i] + dot_f32_padded(row, x_slice, in_pad);
            a1[i] = Self::activate(acc, act);
        }

        let h1_pad = self.h1_pad;
        let mut a2 = [0.0f32; MAX_H2];
        for i in 0..self.h2 {
            let row = &self.w2[i * h1_pad..(i + 1) * h1_pad];
            let acc = self.b2[i] + dot_f32_padded(row, &a1, h1_pad);
            a2[i] = Self::activate(acc, act);
        }

        let h2_pad = self.h2_pad;
        let mut out = if self.num_heads == 1 {
            self.b3[0] + dot_f32_padded(&self.w3[..h2_pad], &a2, h2_pad)
        } else {
            let (g0, g1, g2) = phase_weights_from_max_vp_norm(x_slice[3]);
            let mut acc = 0.0f32;
            if g0 > 0.0 {
                acc += g0 * (self.b3[0] + dot_f32_padded(&self.w3[..h2_pad], &a2, h2_pad));
            }
            if g1 > 0.0 {
                acc +=
                    g1 * (self.b3[1] + dot_f32_padded(&self.w3[h2_pad..2 * h2_pad], &a2, h2_pad));
            }
            if g2 > 0.0 {
                acc += g2
                    * (self.b3[2] + dot_f32_padded(&self.w3[2 * h2_pad..3 * h2_pad], &a2, h2_pad));
            }
            acc
        };
        if !self.w_skip.is_empty() {
            out += dot_f32_padded(&self.w_skip, x_slice, in_pad);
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
        let feats = extract_features_dim(state, p, is_end_of_turn, cached_p7, self.in_dim);
        self.eval_logit(&feats)
    }

    #[inline]
    pub fn eval_opening_antisym(&self, state: &ColonistState, p: usize) -> f32 {
        let v_me = self.eval_state(state, p, true, None);
        let v_opp = self.eval_state(state, 1 - p, true, None);
        0.5 * (v_me - v_opp)
    }
}

/// Unified evaluator combining SPSA `LeafParams` + optional midgame/opening NNUE ensembles
/// + configurable tactical search options.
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
    pub use_smart_tactics: bool,
    pub steal_bonus: f32,
    pub preroll_knight_thresh: f32,
    pub opening_k_extra: usize,
    pub eval_opening_roads: bool,
    pub opening_roads_p3: bool,
    pub tactical_endturn_fix: bool,
}

impl<'a> HybridEval<'a> {
    #[inline]
    fn max_mid_dim(&self) -> usize {
        self.mid_nnues.iter().map(|n| n.in_dim).max().unwrap_or(0)
    }

    #[inline]
    fn max_open_dim(&self) -> usize {
        self.open_nnues.iter().map(|n| n.in_dim).max().unwrap_or(0)
    }

    #[inline]
    pub fn eval_mid_nnue_logit(
        &self,
        state: &ColonistState,
        p: usize,
        is_end_of_turn: bool,
        cached_p7: Option<f32>,
    ) -> f32 {
        if self.mid_nnues.is_empty() {
            return 0.0;
        }
        let feats = extract_features_dim(state, p, is_end_of_turn, cached_p7, self.max_mid_dim());
        let mut sum = 0.0f32;
        for net in self.mid_nnues {
            sum += net.eval_logit(&feats);
        }
        sum / (self.mid_nnues.len() as f32)
    }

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
            v += self.spsa_weight
                * leaf_value_params(state, p, is_end_of_turn, cached_p7, self.params);
        }
        if !self.mid_nnues.is_empty() && self.nnue_weight != 0.0 {
            let feats =
                extract_features_dim(state, p, is_end_of_turn, cached_p7, self.max_mid_dim());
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
            v += self.open_spsa_weight
                * opening_completion_value_params(state, p, self.open_params);
        }
        if !self.open_nnues.is_empty() && self.open_nnue_weight != 0.0 {
            let need = self.max_open_dim();
            let f_me = extract_features_dim(state, p, true, None, need);
            let f_opp = extract_features_dim(state, 1 - p, true, None, need);
            let mut sum = 0.0f32;
            for net in self.open_nnues {
                sum += 0.5 * (net.eval_logit(&f_me) - net.eval_logit(&f_opp));
            }
            v += self.open_nnue_weight * (sum / (self.open_nnues.len() as f32));
        }
        v
    }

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
        if is_end_of_turn && self.tactical_endturn_fix {
            sim.has_played_dev[p] = false;
            sim.has_rolled[p] = false;
            for d in 0..4 {
                sim.devs_owned_at_start[p][d] = sim.devs_in_hand[p][d] > 0;
            }
            sim.num_turns += 1;
        }
        if victim == NO_IDX || !self.use_belief_robber {
            let mut v = self.eval_leaf(&sim, p, is_end_of_turn, cached_p7);
            if victim != NO_IDX {
                v += self.steal_bonus;
            }
            return v;
        }
        let opp = 1 - p;
        let opp_tot = sim.hand_total(opp);
        if opp_tot == 0 {
            return self.eval_leaf(&sim, p, is_end_of_turn, cached_p7);
        }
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

fn greedy_post_gain_eval(
    state: &ColonistState,
    p: usize,
    cached_p7: Option<f32>,
    eval: &HybridEval<'_>,
    max_steps: usize,
) -> f32 {
    let mut dummy_rng = FastRng::new(1);
    let mut cur = *state;
    let mut end_st = cur;
    apply_action(&mut end_st, Action::EndTurn, &mut dummy_rng);
    let mut best_end_v = eval.eval_leaf(&end_st, p, true, cached_p7);

    let mut acts = Vec::with_capacity(64);
    for _ in 0..max_steps {
        if cur.current_player as usize != p || cur.winner != NO_IDX {
            break;
        }
        generate_actions(&cur, &mut acts);
        let mut best_step_v = best_end_v;
        let mut best_nxt: Option<ColonistState> = None;
        for &a in &acts {
            if !is_deterministic_beam_action(a) {
                continue;
            }
            let mut nxt = cur;
            apply_action(&mut nxt, a, &mut dummy_rng);
            if nxt.winner as usize == p || nxt.actual_vp[p] >= nxt.vps_to_win {
                return TERMINAL_WIN_SCORE;
            }
            let v = if !nxt.is_road_building {
                let mut ae = nxt;
                apply_action(&mut ae, Action::EndTurn, &mut dummy_rng);
                eval.eval_leaf(&ae, p, true, cached_p7)
            } else {
                eval.eval_leaf(&nxt, p, false, cached_p7) + 4.0
            };
            if v > best_step_v {
                best_step_v = v;
                best_nxt = Some(nxt);
            }
        }
        if let Some(nxt) = best_nxt {
            best_end_v = best_step_v;
            cur = nxt;
        } else {
            break;
        }
    }
    best_end_v
}

fn best_hybrid_discard_action(
    state: &ColonistState,
    p: usize,
    actions: &[Action],
    cached_p7: Option<f32>,
    eval: &HybridEval<'_>,
) -> Action {
    let k = state.discard_counts[p];
    if k <= 1 {
        let mut best_a = actions[0];
        let mut best_v = f32::NEG_INFINITY;
        let mut rng = FastRng::new(1);
        for &a in actions {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut rng);
            nxt.prompt = Prompt::PlayTurn;
            let v = eval.eval_leaf(&nxt, p, false, cached_p7);
            if v > best_v {
                best_v = v;
                best_a = a;
            }
        }
        return best_a;
    }

    let h = state.hands[p];
    let mut best_v = f32::NEG_INFINITY;
    let mut best_drop = [0u8; 5];

    for d0 in 0..=h[0].min(k) {
        let r1 = k - d0;
        for d1 in 0..=h[1].min(r1) {
            let r2 = r1 - d1;
            for d2 in 0..=h[2].min(r2) {
                let r3 = r2 - d2;
                for d3 in 0..=h[3].min(r3) {
                    let d4 = r3 - d3;
                    if d4 > h[4] {
                        continue;
                    }
                    let mut sim = *state;
                    sim.hands[p][0] -= d0;
                    sim.hands[p][1] -= d1;
                    sim.hands[p][2] -= d2;
                    sim.hands[p][3] -= d3;
                    sim.hands[p][4] -= d4;
                    sim.discard_counts[p] = 0;
                    sim.prompt = Prompt::PlayTurn;
                    let v = eval.eval_leaf(&sim, p, false, cached_p7);
                    if v > best_v {
                        best_v = v;
                        best_drop = [d0, d1, d2, d3, d4];
                    }
                }
            }
        }
    }

    for &a in actions {
        if let Action::Discard(r) = a {
            if best_drop[r as usize] > 0 {
                return a;
            }
        }
    }
    actions[0]
}

fn eval_last_opening_road(
    after_sett: &ColonistState,
    root_p: usize,
    maximizing: bool,
    eval: &HybridEval<'_>,
) -> f32 {
    let mut r_acts = Vec::with_capacity(4);
    generate_actions(after_sett, &mut r_acts);
    if r_acts.is_empty() {
        return eval.eval_opening_leaf(after_sett, root_p);
    }
    let mut dummy_rng = FastRng::new(1);
    let mut best = if maximizing { -1e9f32 } else { 1e9f32 };
    for &ra in &r_acts {
        let mut s = *after_sett;
        apply_action(&mut s, ra, &mut dummy_rng);
        let v = eval.eval_opening_leaf(&s, root_p);
        if (maximizing && v > best) || (!maximizing && v < best) {
            best = v;
        }
    }
    best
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
    let base_k = match num_placed {
        0 => 8,
        1 => 8,
        2 => 10,
        _ => 12,
    };
    scored.truncate(base_k + eval.opening_k_extra);

    let maximizing = cur_p == root_p;
    let mut dummy_rng = FastRng::new(1);
    if maximizing {
        let mut best = -1e9f32;
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let v = if eval.eval_opening_roads && num_placed == 3 {
                eval_last_opening_road(&nxt, root_p, true, eval)
            } else if eval.eval_opening_roads && eval.opening_roads_p3 && num_placed == 2 {
                let mut r_acts = Vec::with_capacity(4);
                generate_actions(&nxt, &mut r_acts);
                if r_acts.is_empty() {
                    opening_minimax_hybrid(&nxt, root_p, alpha, beta, eval)
                } else {
                    let mut r_best = -1e9f32;
                    let mut r_alpha = alpha;
                    for &ra in &r_acts {
                        let mut s = nxt;
                        apply_action(&mut s, ra, &mut dummy_rng);
                        let rv = opening_minimax_hybrid(&s, root_p, r_alpha, beta, eval);
                        if rv > r_best {
                            r_best = rv;
                        }
                        if r_best > r_alpha {
                            r_alpha = r_best;
                        }
                        if beta <= r_alpha {
                            break;
                        }
                    }
                    r_best
                }
            } else {
                let after_road = best_initial_road_state(&nxt, cur_p);
                opening_minimax_hybrid(&after_road, root_p, alpha, beta, eval)
            };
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
            let v = if eval.eval_opening_roads && num_placed == 3 {
                eval_last_opening_road(&nxt, root_p, false, eval)
            } else if eval.eval_opening_roads && eval.opening_roads_p3 && num_placed == 2 {
                let mut r_acts = Vec::with_capacity(4);
                generate_actions(&nxt, &mut r_acts);
                if r_acts.is_empty() {
                    opening_minimax_hybrid(&nxt, root_p, alpha, beta, eval)
                } else {
                    let mut r_best = 1e9f32;
                    let mut r_beta = beta;
                    for &ra in &r_acts {
                        let mut s = nxt;
                        apply_action(&mut s, ra, &mut dummy_rng);
                        let rv = opening_minimax_hybrid(&s, root_p, alpha, r_beta, eval);
                        if rv < r_best {
                            r_best = rv;
                        }
                        if r_best < r_beta {
                            r_beta = r_best;
                        }
                        if r_beta <= alpha {
                            break;
                        }
                    }
                    r_best
                }
            } else {
                let after_road = best_initial_road_state(&nxt, cur_p);
                opening_minimax_hybrid(&after_road, root_p, alpha, beta, eval)
            };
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

#[inline]
fn eval_post_roll_knight(
    state: &ColonistState,
    p: usize,
    cached_p7: Option<f32>,
    eval: &HybridEval<'_>,
) -> (f32, ColonistState) {
    let mut dummy_rng = FastRng::new(1);
    let mut sim = *state;
    apply_action(&mut sim, Action::PlayKnight, &mut dummy_rng);
    if sim.winner as usize == p || sim.actual_vp[p] >= sim.vps_to_win {
        return (TERMINAL_WIN_SCORE, sim);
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
    (best_k, best_after)
}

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

    let base_frontier_v = if !state.is_road_building {
        let mut base_end = *state;
        apply_action(&mut base_end, Action::EndTurn, &mut dummy_rng);
        let base_end_v = eval.eval_leaf(&base_end, p, true, cached_p7);
        push_cand(base_end_v, Action::EndTurn, base_end, false);
        base_end_v
    } else {
        eval.eval_leaf(state, p, false, cached_p7)
    };

    for &a in &actions {
        match a {
            Action::BuyDevCard => {
                let v = eval_buy_dev_hybrid(state, p, cached_p7, eval);
                push_cand(v, a, *state, true);
            }
            Action::PlayKnight => {
                let (best_k, best_after) = eval_post_roll_knight(state, p, cached_p7, eval);
                if best_k >= TERMINAL_WIN_SCORE * 0.5 {
                    return vec![(TERMINAL_WIN_SCORE, a, best_after, true)];
                }
                if best_k > -1e8 {
                    push_cand(best_k, a, best_after, true);
                }
            }
            Action::PlayMonopoly(res) => {
                let exp_steal = state.belief.expected[opp][res as usize];
                let thresh = if eval.use_smart_tactics { 0.75 } else { 1.0 };
                if exp_steal >= thresh {
                    let mut sim = *state;
                    sim.devs_in_hand[p][DEV_MONOPOLY] -= 1;
                    sim.has_played_dev[p] = true;
                    sim.devs_played[p][DEV_MONOPOLY] += 1;
                    let gain = (exp_steal.round().max(1.0) as u8).min(sim.hand_total(opp).max(1));
                    sim.hands[p][res as usize] = sim.hands[p][res as usize].saturating_add(gain);
                    let opp_tot = sim.hand_total(opp);
                    sim.hands[opp] = [opp_tot.saturating_sub(gain), 0, 0, 0, 0];
                    sim.belief.expected[opp][res as usize] = 0.0;
                    let v = if eval.use_smart_tactics || eval.tactical_endturn_fix {
                        greedy_post_gain_eval(&sim, p, cached_p7, eval, 2)
                    } else {
                        eval.eval_leaf(&sim, p, true, cached_p7) + 0.55 * exp_steal
                    };
                    if v >= TERMINAL_WIN_SCORE * 0.5 {
                        return vec![(TERMINAL_WIN_SCORE, a, sim, true)];
                    }
                    push_cand(v, a, *state, true);
                }
            }
            _ => {}
        }
    }

    let mut visited: HashSet<u64> = HashSet::with_capacity(beam_width * max_depth * 6);
    visited.insert(turn_transposition_key(state, p));
    let mut frontier: Vec<(f32, Option<Action>, ColonistState, u8)> =
        Vec::with_capacity(beam_width * 4);
    frontier.push((base_frontier_v, None, *state, 0u8));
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

                    if eval.use_smart_tactics
                        && !nxt.has_played_dev[p]
                        && nxt.devs_in_hand[p][DEV_KNIGHT] > 0
                        && nxt.devs_owned_at_start[p][DEV_KNIGHT]
                    {
                        let (kv, kafter) = eval_post_roll_knight(&nxt, p, cached_p7, eval);
                        if kv >= TERMINAL_WIN_SCORE * 0.5 {
                            return vec![(TERMINAL_WIN_SCORE, ra, kafter, true)];
                        }
                        if kv > end_v {
                            push_cand(kv, ra, kafter, true);
                        }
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

    drop(push_cand);
    if candidates.is_empty() {
        for &a in &actions {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let v = if nxt.winner as usize == p || nxt.actual_vp[p] >= nxt.vps_to_win {
                TERMINAL_WIN_SCORE
            } else {
                eval.eval_leaf(&nxt, p, false, cached_p7)
            };
            candidates.push((v, a, nxt, false));
        }
    }

    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    candidates.truncate(top_k);
    candidates
}

fn rank_opening_settlements(
    state: &ColonistState,
    p: usize,
    eval: &HybridEval<'_>,
) -> Vec<(f32, Action)> {
    let mut actions = Vec::with_capacity(54);
    generate_actions(state, &mut actions);
    let mut scored: Vec<(f32, Action)> = actions
        .iter()
        .filter_map(|&a| match a {
            Action::BuildSettlement(nid) => Some((static_setup_score(state, p, nid as usize), a)),
            _ => None,
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let num_placed = (state.settlements[0] | state.settlements[1]).count_ones();
    let base_k = match num_placed {
        0 => 10,
        1 => 10,
        2 => 12,
        _ => 14,
    };
    scored.truncate(base_k + eval.opening_k_extra);

    let mut out = Vec::with_capacity(scored.len());
    let mut dummy_rng = FastRng::new(1);
    for (_, a) in scored {
        let mut nxt = *state;
        apply_action(&mut nxt, a, &mut dummy_rng);
        let v = if eval.eval_opening_roads && num_placed == 3 {
            eval_last_opening_road(&nxt, p, true, eval)
        } else if eval.eval_opening_roads && eval.opening_roads_p3 && num_placed == 2 {
            let mut r_acts = Vec::with_capacity(4);
            generate_actions(&nxt, &mut r_acts);
            if r_acts.is_empty() {
                opening_minimax_hybrid(&nxt, p, -1e9, 1e9, eval)
            } else {
                let mut r_best = -1e9f32;
                let mut r_alpha = -1e9f32;
                for &ra in &r_acts {
                    let mut s = nxt;
                    apply_action(&mut s, ra, &mut dummy_rng);
                    let rv = opening_minimax_hybrid(&s, p, r_alpha, 1e9, eval);
                    if rv > r_best {
                        r_best = rv;
                    }
                    if r_best > r_alpha {
                        r_alpha = r_best;
                    }
                }
                r_best
            }
        } else {
            let after_road = best_initial_road_state(&nxt, p);
            opening_minimax_hybrid(&after_road, p, -1e9, 1e9, eval)
        };
        out.push((v, a));
    }
    out.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    out
}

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
            let base_k = match num_placed {
                0 => 10,
                1 => 10,
                2 => 12,
                _ => 14,
            };
            scored.truncate(base_k + eval.opening_k_extra);
            let mut best_a = scored[0].1;
            let mut best_v = -1e9f32;
            let mut alpha = -1e9f32;
            let mut dummy_rng = FastRng::new(1);
            for (_, a) in scored {
                let mut nxt = *state;
                apply_action(&mut nxt, a, &mut dummy_rng);
                let v = if eval.eval_opening_roads && num_placed == 3 {
                    eval_last_opening_road(&nxt, p, true, eval)
                } else if eval.eval_opening_roads && eval.opening_roads_p3 && num_placed == 2 {
                    let mut r_acts = Vec::with_capacity(4);
                    generate_actions(&nxt, &mut r_acts);
                    if r_acts.is_empty() {
                        opening_minimax_hybrid(&nxt, p, alpha, 1e9, eval)
                    } else {
                        let mut r_best = -1e9f32;
                        let mut r_alpha = alpha;
                        for &ra in &r_acts {
                            let mut s = nxt;
                            apply_action(&mut s, ra, &mut dummy_rng);
                            let rv = opening_minimax_hybrid(&s, p, r_alpha, 1e9, eval);
                            if rv > r_best {
                                r_best = rv;
                            }
                            if r_best > r_alpha {
                                r_alpha = r_best;
                            }
                        }
                        r_best
                    }
                } else {
                    let after_road = best_initial_road_state(&nxt, p);
                    opening_minimax_hybrid(&after_road, p, alpha, 1e9, eval)
                };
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
            let mut alpha = -1e9f32;
            let mut dummy_rng = FastRng::new(1);
            for &a in &actions {
                let mut nxt = *state;
                apply_action(&mut nxt, a, &mut dummy_rng);
                let v = if !nxt.is_initial_build {
                    eval.eval_opening_leaf(&nxt, p)
                } else {
                    opening_minimax_hybrid(&nxt, p, alpha, 1e9, eval)
                };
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
        Prompt::Discard => {
            if !eval.use_nnue_discard {
                best_discard_action(state, p, &actions)
            } else {
                let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
                best_hybrid_discard_action(state, p, &actions, cached_p7, eval)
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
            if state.is_road_building && !state.has_rolled[p] {
                let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
                let mut best_a = actions[0];
                let mut best_v = f32::NEG_INFINITY;
                let mut dummy_rng = FastRng::new(1);
                for &a in &actions {
                    let mut nxt = *state;
                    apply_action(&mut nxt, a, &mut dummy_rng);
                    let v = if nxt.winner as usize == p || nxt.actual_vp[p] >= nxt.vps_to_win {
                        TERMINAL_WIN_SCORE
                    } else {
                        eval.eval_leaf(&nxt, p, false, cached_p7)
                    };
                    if v > best_v {
                        best_v = v;
                        best_a = a;
                    }
                }
                return best_a;
            }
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
                    let rob_hits_me = tile_has_player_building(state, state.robber_tile as usize, p);
                    let thresh = if rob_hits_me {
                        0.0
                    } else {
                        eval.preroll_knight_thresh
                    };
                    if best_k > base_v + thresh {
                        return Action::PlayKnight;
                    }
                }
                return Action::Roll;
            }
            let cands = collect_hybrid_top_k_plans(state, beam_width, max_depth, eval, 1);
            cands.first().map(|c| c.1).unwrap_or(actions[0])
        }
    }
}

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
    // Strictly hidden-info safe: never peek at opponent's hidden dev cards, owned-at-start flags,
    // hidden VPs, or dev-deck order.
    sim.devs_in_hand[opp] = [0; 5];
    sim.devs_owned_at_start[opp] = [false; 4];
    sim.actual_vp[opp] = sim.visible_vp[opp];
    sim
}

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
    // Use at most 1 midgame net for fast opponent reply selection, then score the post-reply
    // state with the full ensemble for maximum accuracy per millisecond.
    let fast_opp_eval = HybridEval {
        mid_nnues: &eval.mid_nnues[..eval.mid_nnues.len().min(1)],
        open_nnues: &eval.open_nnues[..eval.open_nnues.len().min(1)],
        ..*eval
    };
    let mut ev = 0.0f32;
    let mut dummy_rng = FastRng::new(777);

    for idx in 0..11 {
        let prob = probs[idx];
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
        let mut guard = 0u8;
        while st.winner == NO_IDX && st.prompt != Prompt::PlayTurn && guard < 12 {
            let act = choose_hybrid_action(&st, opp_beam, opp_depth, &fast_opp_eval);
            apply_action(&mut st, act, &mut dummy_rng);
            guard += 1;
        }
        let mut opp_steps = 0u8;
        while st.winner == NO_IDX
            && st.current_player as usize == opp
            && st.prompt == Prompt::PlayTurn
            && opp_steps < 4
        {
            let act = choose_hybrid_action(&st, opp_beam, opp_depth, &fast_opp_eval);
            match act {
                Action::EndTurn => {
                    apply_action(&mut st, Action::EndTurn, &mut dummy_rng);
                    break;
                }
                Action::BuyDevCard => {
                    // Simulate BuyDevCard without reading hidden dev_deck order.
                    if st.dev_deck_len > 0
                        && st.hands[opp][SHEEP] >= 1
                        && st.hands[opp][WHEAT] >= 1
                        && st.hands[opp][ORE] >= 1
                    {
                        st.hands[opp][SHEEP] -= 1;
                        st.hands[opp][WHEAT] -= 1;
                        st.hands[opp][ORE] -= 1;
                        st.bank[SHEEP] += 1;
                        st.bank[WHEAT] += 1;
                        st.bank[ORE] += 1;
                        st.dev_deck_len -= 1;
                        st.devs_in_hand[opp][DEV_KNIGHT] += 1;
                        st.belief.sub_known(opp, SHEEP, 1);
                        st.belief.sub_known(opp, WHEAT, 1);
                        st.belief.sub_known(opp, ORE, 1);
                    }
                    apply_action(&mut st, Action::EndTurn, &mut dummy_rng);
                    break;
                }
                Action::PlayKnight | Action::PlayMonopoly(_) => {
                    apply_action(&mut st, Action::EndTurn, &mut dummy_rng);
                    break;
                }
                _ => {
                    apply_action(&mut st, act, &mut dummy_rng);
                    opp_steps += 1;
                }
            }
        }
        if st.winner == NO_IDX && st.current_player as usize == opp && !st.is_road_building {
            apply_action(&mut st, Action::EndTurn, &mut dummy_rng);
        }
        let v = if st.winner as usize == opp || st.actual_vp[opp] >= st.vps_to_win {
            -CHANCE_WIN_UTILITY
        } else if st.winner as usize == viewer || st.actual_vp[viewer] >= st.vps_to_win {
            CHANCE_WIN_UTILITY
        } else {
            // Keep `is_end_of_turn = true` so NNUE feature f[6] stays 100% in-distribution.
            eval.eval_leaf(&st, viewer, true, None)
        };
        ev += prob * v;
    }
    ev
}

#[allow(clippy::too_many_arguments)]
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
    if state.prompt != Prompt::PlayTurn
        || state.is_road_building
        || !state.has_rolled[state.current_player as usize]
        || top_k <= 1
    {
        return choose_hybrid_action(state, beam_width, max_depth, eval);
    }
    let p = state.current_player as usize;
    let cands = collect_hybrid_top_k_plans(state, beam_width, max_depth, eval, top_k);
    if cands.len() <= 1 || cands[0].0 >= TERMINAL_WIN_SCORE * 0.5 {
        return cands
            .first()
            .map(|c| c.1)
            .unwrap_or_else(|| choose_hybrid_action(state, beam_width, max_depth, eval));
    }
    if cands[0].0 - cands[1].0 > close_margin {
        return cands[0].1;
    }

    let cached_p7 = Some(state.dice.seven_probability(1 - p) as f32);
    let mut base_exp_cache: Option<(f32, f32)> = None;
    let mut get_base_exp = || -> (f32, f32) {
        if let Some(pair) = base_exp_cache {
            return pair;
        }
        let mut rng = FastRng::new(1);
        let mut base_end = *state;
        apply_action(&mut base_end, Action::EndTurn, &mut rng);
        let base_stat = eval.eval_leaf(&base_end, p, true, cached_p7);
        let base_exp = exact_opponent_expectimax_hybrid(&base_end, p, eval, opp_beam, opp_depth);
        base_exp_cache = Some((base_stat, base_exp));
        (base_stat, base_exp)
    };

    let mut best_a = cands[0].1;
    let mut best_score = f32::NEG_INFINITY;
    for &(static_v, first_a, ref end_st, is_stoch) in &cands {
        if cands[0].0 - static_v > close_margin {
            continue;
        }
        let exp_v = if !is_stoch {
            exact_opponent_expectimax_hybrid(end_st, p, eval, opp_beam, opp_depth)
        } else if first_a == Action::BuyDevCard
            && end_st.dev_deck_len > 0
            && end_st.hands[p][SHEEP] >= 1
            && end_st.hands[p][WHEAT] >= 1
            && end_st.hands[p][ORE] >= 1
        {
            // Opponent's next turn does not depend on which hidden dev card we just drew.
            let mut buy_end = *end_st;
            buy_end.hands[p][SHEEP] -= 1;
            buy_end.hands[p][WHEAT] -= 1;
            buy_end.hands[p][ORE] -= 1;
            buy_end.bank[SHEEP] += 1;
            buy_end.bank[WHEAT] += 1;
            buy_end.bank[ORE] += 1;
            buy_end.dev_deck_len -= 1;
            buy_end.belief.sub_known(p, SHEEP, 1);
            buy_end.belief.sub_known(p, WHEAT, 1);
            buy_end.belief.sub_known(p, ORE, 1);
            let mut buy_rng = FastRng::new(1);
            apply_action(&mut buy_end, Action::EndTurn, &mut buy_rng);
            let buy_no_card_stat = eval.eval_leaf(&buy_end, p, true, cached_p7);
            let buy_no_card_exp =
                exact_opponent_expectimax_hybrid(&buy_end, p, eval, opp_beam, opp_depth);
            buy_no_card_exp + (static_v - buy_no_card_stat)
        } else {
            // Keep PlayKnight / PlayMonopoly calibrated on the same scale as expectimax plans.
            let (base_stat, base_exp) = get_base_exp();
            base_exp + (static_v - base_stat)
        };
        let score = (1.0 - exp_blend) * static_v + exp_blend * exp_v;
        if score > best_score {
            best_score = score;
            best_a = first_a;
        }
    }
    best_a
}

pub struct GameSamples {
    pub features: Vec<f32>,
    pub y_win: Vec<f32>,
    pub y_vp_diff: Vec<f32>,
    pub v_search: Vec<f32>,
    pub y_aux: Vec<f32>,
    pub game_ids: Vec<u32>,
    pub turns: Vec<u16>,
}

#[allow(clippy::too_many_arguments)]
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

    let mut raw: Vec<([f32; NNUE_FEATURES], usize, u16, f32)> = Vec::with_capacity(96);
    let mut ticks = 0u32;

    while st.winner == NO_IDX && ticks < 2500 {
        let p = st.current_player as usize;
        let a = if st.prompt == Prompt::BuildInitialSettlement
            && (exp_rng.next_f64() as f32) < open_eps
        {
            let mut acts = Vec::with_capacity(54);
            generate_actions(&st, &mut acts);
            let mut scored: Vec<(f32, Action)> = acts
                .iter()
                .filter_map(|&act| match act {
                    Action::BuildSettlement(nid) => {
                        Some((static_setup_score(&st, p, nid as usize), act))
                    }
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
            && !st.is_road_building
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
            let f_prev = extract_features(&st, p, true, None);
            let v_prev = if !eval.mid_nnues.is_empty() {
                let mut s = 0.0f32;
                for net in eval.mid_nnues {
                    s += net.eval_logit(&f_prev);
                }
                s / (eval.mid_nnues.len() as f32)
            } else {
                0.0
            };
            raw.push((f_prev, p, st.num_turns, v_prev));

            let f_next = extract_features(&st, 1 - p, false, None);
            let v_next = if !eval.mid_nnues.is_empty() {
                let mut s = 0.0f32;
                for net in eval.mid_nnues {
                    s += net.eval_logit(&f_next);
                }
                s / (eval.mid_nnues.len() as f32)
            } else {
                0.0
            };
            raw.push((f_next, 1 - p, st.num_turns, v_next));
        }
    }

    let mut out = GameSamples {
        features: Vec::new(),
        y_win: Vec::new(),
        y_vp_diff: Vec::new(),
        v_search: Vec::new(),
        y_aux: Vec::new(),
        game_ids: Vec::new(),
        turns: Vec::new(),
    };
    if st.winner == NO_IDX || raw.is_empty() {
        return out;
    }

    let final_turns = st.num_turns;
    let n = raw.len();
    let take = samples_per_game.min(n);
    out.features.reserve(take * NNUE_FEATURES);
    out.y_win.reserve(take);
    out.y_vp_diff.reserve(take);
    out.v_search.reserve(take);
    out.y_aux.reserve(take * 4);
    out.game_ids.reserve(take);
    out.turns.reserve(take);

    let step = (n as f32) / (take as f32);
    let offset = (exp_rng.next_f64() as f32) * step;
    for i in 0..take {
        let idx = (((i as f32) * step + offset) as usize).min(n - 1);
        let (feats, viewer, turn, vs) = &raw[idx];
        let v = *viewer;
        let win = if st.winner as usize == v { 1.0f32 } else { 0.0f32 };
        let vp_diff = ((st.actual_vp[v] as i32) - (st.actual_vp[1 - v] as i32)) as f32 / 15.0;
        let won_lr = if st.longest_road_holder as usize == v { 1.0f32 } else { 0.0f32 };
        let won_la = if st.largest_army_holder as usize == v { 1.0f32 } else { 0.0f32 };
        let turns_left = (final_turns.saturating_sub(*turn).min(80) as f32) / 80.0;
        let my_final_vp = (st.actual_vp[v].min(15) as f32) / 15.0;

        out.features.extend_from_slice(feats);
        out.y_win.push(win);
        out.y_vp_diff.push(vp_diff);
        out.v_search.push(*vs);
        out.y_aux.extend_from_slice(&[won_lr, won_la, turns_left, my_final_vp]);
        out.game_ids.push(game_id);
        out.turns.push(*turn);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn collect_one_opening_rct_game(
    seed: u64,
    game_id: u32,
    eval: &HybridEval<'_>,
    beam_width: usize,
    max_depth: usize,
    top_k_open: usize,
    onpolicy_prob: f32,
) -> GameSamples {
    let mut st = ColonistState::new(seed);
    let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(19));
    let mut exp_rng = FastRng::new(seed.wrapping_mul(11400714819323198485).wrapping_add(13));
    let mut f0_opt: Option<[f32; NNUE_FEATURES]> = None;
    let mut f1_opt: Option<[f32; NNUE_FEATURES]> = None;
    let mut ticks = 0u32;

    let use_onpolicy_game = onpolicy_prob > 0.0
        && !eval.open_nnues.is_empty()
        && (exp_rng.next_f64() as f32) < onpolicy_prob;

    while st.winner == NO_IDX && ticks < 2500 {
        let p = st.current_player as usize;
        let a = if st.prompt == Prompt::BuildInitialSettlement {
            if use_onpolicy_game {
                let ranked = rank_opening_settlements(&st, p, eval);
                let k = ranked.len().min(3);
                if k > 0 {
                    ranked[exp_rng.gen_range(k)].1
                } else {
                    choose_hybrid_action(&st, beam_width, max_depth, eval)
                }
            } else {
                let mut acts = Vec::with_capacity(54);
                generate_actions(&st, &mut acts);
                let mut scored: Vec<(f32, Action)> = acts
                    .iter()
                    .filter_map(|&act| match act {
                        Action::BuildSettlement(nid) => {
                            Some((static_setup_score(&st, p, nid as usize), act))
                        }
                        _ => None,
                    })
                    .collect();
                scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                let k = scored.len().min(top_k_open.max(1));
                scored[exp_rng.gen_range(k)].1
            }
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
        v_search: Vec::new(),
        y_aux: Vec::new(),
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

#[allow(clippy::too_many_arguments)]
pub fn play_hybrid_pair(
    seed: u64,
    cand: &HybridEval<'_>,
    opp: &HybridEval<'_>,
    cand_beam_width: usize,
    cand_max_depth: usize,
    opp_beam_width: usize,
    opp_max_depth: usize,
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
                        cand_beam_width,
                        cand_max_depth,
                        cand,
                        cand_exp_topk,
                        cand_exp_margin,
                        4,
                        2,
                        cand_exp_blend,
                    )
                } else {
                    choose_hybrid_action(&st, cand_beam_width, cand_max_depth, cand)
                }
            } else {
                choose_hybrid_action(&st, opp_beam_width, opp_max_depth, opp)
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
