//! High-speed hidden-info-safe Rust Colonist 1v1 planner (exact P V2 parity) + CRN belief rollouts.

use std::collections::HashSet;

use crate::actions::{apply_action, apply_action_with_outcome, generate_actions, ForcedOutcome};
use crate::dice::FastRng;
use crate::state::{
    tile_has_player_building, Action, ColonistState, Prompt, BRICK, DEV_KNIGHT, DEV_MONOPOLY,
    DEV_ROAD_BUILDING, DEV_VP, DEV_YOP, ORE, PORT_3TO1, SHEEP, WHEAT, WOOD,
};
use crate::topology::{
    number_probability, EDGES, NODE_DEGREE, NODE_EDGES, NODE_NEIGHBORS, NODE_TILES,
    NODE_TILE_COUNT, NO_IDX, TILE_NODES,
};

pub const TERMINAL_WIN_SCORE: f32 = 1_000_000.0;
const CHANCE_WIN_UTILITY: f32 = 220.0;
const RES_WEIGHTS: [f32; 5] = [1.00, 1.00, 0.90, 1.15, 1.12];

pub const NUM_LEAF_PARAMS: usize = 39;

/// Parameterized, strictly hidden-info-safe Colonist 1v1 evaluator weights.
/// `LeafParams::default()` reproduces `ColonistPlannerPlayer P` V2 bit-for-bit.
#[derive(Clone, Copy, Debug)]
pub struct LeafParams {
    pub res_weights: [f32; 5],       // 0..5
    pub prod_weight: f32,            // 5
    pub prod_decay_start: f32,       // 6
    pub prod_decay_slope: f32,       // 7
    pub variety_weight: f32,         // 8
    pub vp_endgame_slope: f32,       // 9
    pub city_min_weight: f32,        // 10 (NEW: min(ORE/3, WHEAT/2))
    pub ows_min_weight: f32,         // 11 (NEW: min(ORE, WHEAT, SHEEP))
    pub road_min_weight: f32,        // 12 (NEW: min(WOOD, BRICK))
    pub port_3to1_base: f32,         // 13
    pub port_3to1_prod: f32,         // 14
    pub port_2to1_prod: f32,         // 15
    pub robber_conc_penalty: f32,    // 16 (NEW: max_single_tile_prod penalty)
    pub exp_best0: f32,              // 17
    pub exp_best1: f32,              // 18
    pub exp_num0: f32,               // 19
    pub exp_opp_weight: f32,         // 20
    pub road_1_away: f32,            // 21
    pub road_2_away: f32,            // 22
    pub road_lead: f32,              // 23
    pub army_1_away: f32,            // 24
    pub army_2_away: f32,            // 25
    pub swing_mult: f32,             // 26
    pub dev_knight: f32,             // 27
    pub dev_yop: f32,                // 28
    pub dev_mono: f32,               // 29
    pub dev_rb: f32,                 // 30
    pub opp_dev_penalty: f32,        // 31
    pub own_safe_card: f32,          // 32
    pub own_readiness: f32,          // 33
    pub discard_risk_mult: f32,      // 34
    pub opp_card_penalty: f32,       // 35
    pub open_missing_wheat: f32,     // 36
    pub open_missing_ore: f32,       // 37
    pub open_num_div: f32,           // 38
}

impl Default for LeafParams {
    fn default() -> Self {
        Self {
            res_weights: RES_WEIGHTS,
            prod_weight: 32.0,
            prod_decay_start: 8.0,
            prod_decay_slope: 0.08,
            variety_weight: 2.2,
            vp_endgame_slope: 1.5,
            city_min_weight: 0.0,
            ows_min_weight: 0.0,
            road_min_weight: 0.0,
            port_3to1_base: 1.6,
            port_3to1_prod: 4.5,
            port_2to1_prod: 16.0,
            robber_conc_penalty: 0.0,
            exp_best0: 6.5,
            exp_best1: 3.5,
            exp_num0: 1.2,
            exp_opp_weight: 0.55,
            road_1_away: 2.6,
            road_2_away: 1.0,
            road_lead: 0.45,
            army_1_away: 3.0,
            army_2_away: 1.2,
            swing_mult: 1.6,
            dev_knight: 1.9,
            dev_yop: 2.9,
            dev_mono: 2.8,
            dev_rb: 2.4,
            opp_dev_penalty: 2.1,
            own_safe_card: 0.60,
            own_readiness: 2.0,
            discard_risk_mult: 1.65,
            opp_card_penalty: 0.45,
            open_missing_wheat: 3.2,
            open_missing_ore: 2.4,
            open_num_div: 0.35,
        }
    }
}

impl LeafParams {
    pub fn to_vec(&self) -> Vec<f32> {
        vec![
            self.res_weights[0], self.res_weights[1], self.res_weights[2],
            self.res_weights[3], self.res_weights[4],
            self.prod_weight, self.prod_decay_start, self.prod_decay_slope,
            self.variety_weight, self.vp_endgame_slope,
            self.city_min_weight, self.ows_min_weight, self.road_min_weight,
            self.port_3to1_base, self.port_3to1_prod, self.port_2to1_prod,
            self.robber_conc_penalty,
            self.exp_best0, self.exp_best1, self.exp_num0, self.exp_opp_weight,
            self.road_1_away, self.road_2_away, self.road_lead,
            self.army_1_away, self.army_2_away, self.swing_mult,
            self.dev_knight, self.dev_yop, self.dev_mono, self.dev_rb,
            self.opp_dev_penalty, self.own_safe_card, self.own_readiness,
            self.discard_risk_mult, self.opp_card_penalty,
            self.open_missing_wheat, self.open_missing_ore, self.open_num_div,
        ]
    }

    pub fn from_slice(v: &[f32]) -> Option<Self> {
        if v.len() != NUM_LEAF_PARAMS {
            return None;
        }
        Some(Self {
            res_weights: [
                v[0].clamp(0.3, 2.5),
                v[1].clamp(0.3, 2.5),
                v[2].clamp(0.3, 2.5),
                v[3].clamp(0.3, 2.5),
                v[4].clamp(0.3, 2.5),
            ],
            prod_weight: v[5].clamp(8.0, 90.0),
            prod_decay_start: v[6].clamp(2.0, 14.0),
            prod_decay_slope: v[7].clamp(0.0, 0.25),
            variety_weight: v[8].clamp(0.0, 8.0),
            vp_endgame_slope: v[9].clamp(0.0, 8.0),
            city_min_weight: v[10].clamp(0.0, 120.0),
            ows_min_weight: v[11].clamp(0.0, 80.0),
            road_min_weight: v[12].clamp(0.0, 80.0),
            port_3to1_base: v[13].clamp(0.0, 6.0),
            port_3to1_prod: v[14].clamp(0.0, 20.0),
            port_2to1_prod: v[15].clamp(0.0, 45.0),
            robber_conc_penalty: v[16].clamp(0.0, 40.0),
            exp_best0: v[17].clamp(0.0, 20.0),
            exp_best1: v[18].clamp(0.0, 15.0),
            exp_num0: v[19].clamp(0.0, 5.0),
            exp_opp_weight: v[20].clamp(0.0, 1.5),
            road_1_away: v[21].clamp(0.0, 10.0),
            road_2_away: v[22].clamp(0.0, 6.0),
            road_lead: v[23].clamp(0.0, 3.0),
            army_1_away: v[24].clamp(0.0, 10.0),
            army_2_away: v[25].clamp(0.0, 6.0),
            swing_mult: v[26].clamp(0.8, 3.0),
            dev_knight: v[27].clamp(0.2, 6.0),
            dev_yop: v[28].clamp(0.5, 8.0),
            dev_mono: v[29].clamp(0.5, 8.0),
            dev_rb: v[30].clamp(0.2, 7.0),
            opp_dev_penalty: v[31].clamp(0.0, 6.0),
            own_safe_card: v[32].clamp(0.1, 2.0),
            own_readiness: v[33].clamp(0.0, 8.0),
            discard_risk_mult: v[34].clamp(0.2, 5.0),
            opp_card_penalty: v[35].clamp(0.0, 2.0),
            open_missing_wheat: v[36].clamp(0.0, 10.0),
            open_missing_ore: v[37].clamp(0.0, 10.0),
            open_num_div: v[38].clamp(0.0, 2.0),
        })
    }
}

/// Helper: maximum single-tile production concentration for `p` (robber risk!).
#[inline]
pub(crate) fn max_single_tile_prod(state: &ColonistState, p: usize) -> f32 {
    let mut tile_p = [0.0f32; 19];
    let mut s = state.settlements[p];
    while s != 0 {
        let nid = s.trailing_zeros() as usize;
        s &= s - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            if state.tile_resource[tid] < 5 {
                tile_p[tid] += number_probability(state.tile_number[tid]);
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
            if state.tile_resource[tid] < 5 {
                tile_p[tid] += 2.0 * number_probability(state.tile_number[tid]);
            }
        }
    }
    let mut mx = 0.0f32;
    for &v in &tile_p {
        if v > mx {
            mx = v;
        }
    }
    mx
}

/// Parameterized leaf evaluator (`LeafParams::default()` == exact `P` V2!).
pub fn leaf_value_params(
    state: &ColonistState,
    p: usize,
    is_end_of_turn: bool,
    cached_p7: Option<f32>,
    params: &LeafParams,
) -> f32 {
    if state.winner != NO_IDX {
        return if state.winner as usize == p {
            TERMINAL_WIN_SCORE
        } else {
            -TERMINAL_WIN_SCORE
        };
    }
    let my_vps = state.actual_vp[p];
    if my_vps >= state.vps_to_win {
        return TERMINAL_WIN_SCORE;
    }

    let opp = 1 - p;
    let opp_vps = state.visible_vp[opp];
    let max_vps = my_vps.max(opp_vps) as f32;
    let vp_weight = 10.0 + params.vp_endgame_slope * (max_vps - 10.0).max(0.0);
    let prod_scale = (1.0 - (max_vps - params.prod_decay_start).max(0.0) * params.prod_decay_slope).max(0.30);

    let mut score = vp_weight * ((my_vps as f32) - (opp_vps as f32));

    // 1. Effective resource production, variety, and engine synergies.
    let my_prod = state.effective_production(p, true);
    let opp_prod = state.effective_production(opp, true);
    let mut my_wprod = 0.0f32;
    let mut opp_wprod = 0.0f32;
    let mut my_var = 0i32;
    let mut opp_var = 0i32;
    for r in 0..5 {
        my_wprod += my_prod[r] * params.res_weights[r];
        opp_wprod += opp_prod[r] * params.res_weights[r];
        if my_prod[r] > 0.0 {
            my_var += 1;
        }
        if opp_prod[r] > 0.0 {
            opp_var += 1;
        }
    }
    score += params.prod_weight * prod_scale * (my_wprod - opp_wprod);
    score += params.variety_weight * prod_scale * ((my_var - opp_var) as f32);

    if params.city_min_weight > 0.0 {
        let my_cm = (my_prod[ORE] / 3.0).min(my_prod[WHEAT] / 2.0);
        let opp_cm = (opp_prod[ORE] / 3.0).min(opp_prod[WHEAT] / 2.0);
        score += params.city_min_weight * prod_scale * (my_cm - opp_cm);
    }
    if params.ows_min_weight > 0.0 {
        let my_o = my_prod[ORE].min(my_prod[WHEAT]).min(my_prod[SHEEP]);
        let opp_o = opp_prod[ORE].min(opp_prod[WHEAT]).min(opp_prod[SHEEP]);
        score += params.ows_min_weight * prod_scale * (my_o - opp_o);
    }
    if params.road_min_weight > 0.0 {
        let my_r = my_prod[WOOD].min(my_prod[BRICK]);
        let opp_r = opp_prod[WOOD].min(opp_prod[BRICK]);
        score += params.road_min_weight * prod_scale * (my_r - opp_r);
    }
    if params.robber_conc_penalty > 0.0 {
        let my_mc = max_single_tile_prod(state, p);
        let opp_mc = max_single_tile_prod(state, opp);
        score -= params.robber_conc_penalty * prod_scale * (my_mc - opp_mc);
    }

    let mut tile_mask = 0u32;
    let mut b = state.buildings_mask(p);
    while b != 0 {
        let nid = b.trailing_zeros() as usize;
        b &= b - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            tile_mask |= 1u32 << NODE_TILES[nid][i];
        }
    }
    score += 0.18 * prod_scale * (tile_mask.count_ones() as f32);

    // 2. Port synergy.
    let my_ports = state.player_ports_mask(p);
    let opp_ports = state.player_ports_mask(opp);
    let pv = |ports: u8, prod: &[f32; 5]| -> f32 {
        let mut v = 0.0f32;
        let tot: f32 = prod.iter().sum();
        if (ports & (1u8 << 5)) != 0 {
            v += params.port_3to1_base + params.port_3to1_prod * tot;
        }
        for r in 0..5 {
            if (ports & (1u8 << r)) != 0 {
                v += 1.1 + params.port_2to1_prod * prod[r];
            }
        }
        v
    };
    score += prod_scale * (pv(my_ports, &my_prod) - pv(opp_ports, &opp_prod));

    // 3. Expansion & reachability.
    let my_exp = expansion_score_params(state, p, &my_prod, my_ports, params);
    let opp_exp = expansion_score_params(state, opp, &opp_prod, opp_ports, params);
    score += prod_scale * (my_exp - params.exp_opp_weight * opp_exp);

    // 4. Longest Road & Largest Army race.
    let my_has_road = state.longest_road_holder as usize == p;
    let opp_has_road = state.longest_road_holder as usize == opp;
    let my_rl = state.road_len[p];
    let opp_rl = state.road_len[opp];
    if !my_has_road {
        let target = 5u8.max(opp_rl + 1);
        let needed = target.saturating_sub(my_rl);
        if needed > 0 && needed <= state.roads_left[p] {
            let swing = if opp_has_road { params.swing_mult } else { 1.0 };
            if needed == 1 {
                score += params.road_1_away * swing;
            } else if needed == 2 {
                score += params.road_2_away * swing;
            } else {
                score += 0.25 * (my_rl as f32);
            }
        }
    } else {
        score += params.road_lead * (my_rl.saturating_sub(opp_rl).min(3) as f32);
    }

    let my_has_army = state.largest_army_holder as usize == p;
    let opp_has_army = state.largest_army_holder as usize == opp;
    let my_k = state.devs_played[p][DEV_KNIGHT];
    let opp_k = state.devs_played[opp][DEV_KNIGHT];
    if !my_has_army {
        let target = 3u8.max(opp_k + 1);
        let needed = target.saturating_sub(my_k);
        let swing = if opp_has_army { params.swing_mult } else { 1.0 };
        if needed == 1 {
            score += params.army_1_away * swing;
        } else if needed == 2 {
            score += params.army_2_away * swing;
        } else {
            score += 0.35 * (my_k as f32);
        }
    } else {
        score += 0.55 * (my_k.saturating_sub(opp_k).min(3) as f32);
    }

    // 5. Dev cards.
    score += params.dev_knight * (state.devs_in_hand[p][DEV_KNIGHT] as f32);
    score += params.dev_yop * (state.devs_in_hand[p][DEV_YOP] as f32);
    score += params.dev_mono * (state.devs_in_hand[p][DEV_MONOPOLY] as f32);
    if state.roads_left[p] >= 2 {
        score += params.dev_rb * (state.devs_in_hand[p][DEV_ROAD_BUILDING] as f32);
    } else if state.roads_left[p] == 1 {
        score += 0.5 * params.dev_rb * (state.devs_in_hand[p][DEV_ROAD_BUILDING] as f32);
    }
    score -= params.opp_dev_penalty * (state.dev_in_hand_total(opp) as f32);

    // 6. Own hand value, port-aware readiness, and Colonist >9 discard risk.
    let num_own = state.hand_total(p);
    let safe_cards = num_own.min(state.discard_limit) as f32;
    let excess_cards = num_own.saturating_sub(state.discard_limit) as f32;
    score += params.own_safe_card * safe_cards + 0.15 * excess_cards;
    score += params.own_readiness * own_hand_readiness(state, p, my_ports);

    if is_end_of_turn && num_own > state.discard_limit && !state.is_initial_build {
        let p7 = cached_p7.unwrap_or_else(|| state.dice.seven_probability(opp) as f32);
        let lost = (num_own / 2) as f32;
        score -= params.discard_risk_mult * lost * (p7 / (1.0 / 6.0));
    }

    let opp_cards = state.hand_total(opp).min(state.discard_limit) as f32;
    score -= params.opp_card_penalty * opp_cards;

    score
}

#[inline]
fn expansion_score_params(
    state: &ColonistState,
    p: usize,
    prod: &[f32; 5],
    ports: u8,
    params: &LeafParams,
) -> f32 {
    let setts_left = state.setts_left[p];
    if setts_left == 0 {
        return 0.0;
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

    let opp_buildings = state.buildings_mask(1 - p);
    let occupied_roads = state.roads[0] | state.roads[1];
    let mut one_road_mask = 0u64;
    let mut zn = zero_nodes & !opp_buildings;
    while zn != 0 {
        let nid = zn.trailing_zeros() as usize;
        zn &= zn - 1;
        let deg = NODE_DEGREE[nid] as usize;
        for i in 0..deg {
            let nb = NODE_NEIGHBORS[nid][i] as usize;
            let nb_bit = 1u64 << nb;
            if (zero_nodes & nb_bit) != 0 {
                continue;
            }
            let eid = NODE_EDGES[nid][i];
            if (occupied_roads & (1u128 << eid)) != 0 {
                continue;
            }
            if (state.board_buildable & nb_bit) != 0 {
                one_road_mask |= nb_bit;
            }
        }
    }

    let mut best_1 = 0.0f32;
    let mut m1 = one_road_mask;
    while m1 != 0 {
        let nid = m1.trailing_zeros() as usize;
        m1 &= m1 - 1;
        let q = node_quality(state, nid, prod, ports);
        if q > best_1 {
            best_1 = q;
        }
    }

    params.exp_best0 * best_0
        + params.exp_best1 * best_1
        + params.exp_num0 * (num_0.min(setts_left).min(3) as f32)
}

/// Exact Rust port of `colonist_1v1_leaf_value` (~10 pts = 1 VP).
/// Strictly invariant to opponent hidden hand mix, hidden dev types, hidden VPs, and dev-deck order.
pub fn leaf_value(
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
    let my_vps = state.actual_vp[p];
    if my_vps >= state.vps_to_win {
        return TERMINAL_WIN_SCORE;
    }

    let opp = 1 - p;
    let opp_vps = state.visible_vp[opp];
    let max_vps = my_vps.max(opp_vps);
    let vp_weight = 10.0 + 1.5 * ((max_vps.saturating_sub(10)) as f32);
    let prod_scale = (1.0 - ((max_vps.saturating_sub(8)) as f32) * 0.08).max(0.35);

    let mut score = vp_weight * ((my_vps as f32) - (opp_vps as f32));

    // 1. Effective resource production & variety.
    let my_prod = state.effective_production(p, true);
    let opp_prod = state.effective_production(opp, true);
    let mut my_wprod = 0.0f32;
    let mut opp_wprod = 0.0f32;
    let mut my_var = 0i32;
    let mut opp_var = 0i32;
    for r in 0..5 {
        my_wprod += my_prod[r] * RES_WEIGHTS[r];
        opp_wprod += opp_prod[r] * RES_WEIGHTS[r];
        if my_prod[r] > 0.0 {
            my_var += 1;
        }
        if opp_prod[r] > 0.0 {
            opp_var += 1;
        }
    }
    score += 32.0 * prod_scale * (my_wprod - opp_wprod);
    score += 2.2 * prod_scale * ((my_var - opp_var) as f32);

    // Distinct tiles touched by my buildings.
    let mut tile_mask = 0u32;
    let mut b = state.buildings_mask(p);
    while b != 0 {
        let nid = b.trailing_zeros() as usize;
        b &= b - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            tile_mask |= 1u32 << NODE_TILES[nid][i];
        }
    }
    score += 0.18 * prod_scale * (tile_mask.count_ones() as f32);

    // 2. Port synergy.
    let my_ports = state.player_ports_mask(p);
    let opp_ports = state.player_ports_mask(opp);
    score += prod_scale * (port_value(my_ports, &my_prod) - port_value(opp_ports, &opp_prod));

    // 3. Expansion & reachability (0-road + 1-road spots, own vs opponent).
    let my_exp = expansion_score(state, p, &my_prod, my_ports);
    let opp_exp = expansion_score(state, opp, &opp_prod, opp_ports);
    score += prod_scale * (my_exp - 0.55 * opp_exp);

    // 4. Longest Road & Largest Army race.
    let my_has_road = state.longest_road_holder as usize == p;
    let opp_has_road = state.longest_road_holder as usize == opp;
    let my_rl = state.road_len[p];
    let opp_rl = state.road_len[opp];
    if !my_has_road {
        let target = 5u8.max(opp_rl + 1);
        let needed = target.saturating_sub(my_rl);
        if needed > 0 && needed <= state.roads_left[p] {
            let swing = if opp_has_road { 1.6 } else { 1.0 };
            if needed == 1 {
                score += 2.6 * swing;
            } else if needed == 2 {
                score += 1.0 * swing;
            } else {
                score += 0.25 * (my_rl as f32);
            }
        }
    } else {
        let lead = my_rl.saturating_sub(opp_rl).min(3) as f32;
        score += 0.45 * lead;
    }

    let my_has_army = state.largest_army_holder as usize == p;
    let opp_has_army = state.largest_army_holder as usize == opp;
    let my_k = state.devs_played[p][DEV_KNIGHT];
    let opp_k = state.devs_played[opp][DEV_KNIGHT];
    if !my_has_army {
        let target = 3u8.max(opp_k + 1);
        let needed = target.saturating_sub(my_k);
        let swing = if opp_has_army { 1.6 } else { 1.0 };
        if needed == 1 {
            score += 3.0 * swing;
        } else if needed == 2 {
            score += 1.2 * swing;
        } else {
            score += 0.35 * (my_k as f32);
        }
    } else {
        let lead = my_k.saturating_sub(opp_k).min(3) as f32;
        score += 0.55 * lead;
    }

    // 5. Own private dev cards & opponent public dev count.
    score += 1.9 * (state.devs_in_hand[p][DEV_KNIGHT] as f32);
    score += 2.9 * (state.devs_in_hand[p][DEV_YOP] as f32);
    score += 2.8 * (state.devs_in_hand[p][DEV_MONOPOLY] as f32);
    if state.roads_left[p] >= 2 {
        score += 2.4 * (state.devs_in_hand[p][DEV_ROAD_BUILDING] as f32);
    } else if state.roads_left[p] == 1 {
        score += 1.2 * (state.devs_in_hand[p][DEV_ROAD_BUILDING] as f32);
    }
    score -= 2.1 * (state.dev_in_hand_total(opp) as f32);

    // 6. Own hand value, port-aware readiness, and Colonist >9 discard risk.
    let num_own = state.hand_total(p);
    let safe_cards = num_own.min(state.discard_limit) as f32;
    let excess_cards = num_own.saturating_sub(state.discard_limit) as f32;
    score += 0.60 * safe_cards + 0.15 * excess_cards;
    score += 2.0 * own_hand_readiness(state, p, my_ports);

    if is_end_of_turn && num_own > state.discard_limit && !state.is_initial_build {
        let p7 = cached_p7.unwrap_or_else(|| state.dice.seven_probability(opp) as f32);
        let lost = (num_own / 2) as f32;
        score -= 1.65 * lost * (p7 / (1.0 / 6.0));
    }

    let opp_cards = state.hand_total(opp).min(state.discard_limit) as f32;
    score -= 0.45 * opp_cards;

    score
}

#[inline]
fn port_value(ports: u8, prod: &[f32; 5]) -> f32 {
    let mut v = 0.0f32;
    let tot: f32 = prod.iter().sum();
    if (ports & (1u8 << 5)) != 0 {
        v += 1.6 + 4.5 * tot;
    }
    for r in 0..5 {
        if (ports & (1u8 << r)) != 0 {
            v += 1.1 + 16.0 * prod[r];
        }
    }
    v
}

#[inline]
pub(crate) fn node_quality(state: &ColonistState, nid: usize, existing_prod: &[f32; 5], ports: u8) -> f32 {
    let tc = NODE_TILE_COUNT[nid] as usize;
    let mut q = 0.0f32;
    for i in 0..tc {
        let tid = NODE_TILES[nid][i] as usize;
        let res = state.tile_resource[tid];
        if res < 5 {
            let r = res as usize;
            let prob = number_probability(state.tile_number[tid]);
            let scarcity = if existing_prod[r] <= 0.0 { 1.35 } else { 1.0 };
            q += prob * RES_WEIGHTS[r] * scarcity;
        }
    }
    let pr = state.node_port[nid];
    if pr != NO_IDX && (ports & (1u8 << pr)) == 0 {
        if pr == PORT_3TO1 {
            q += 0.06;
        } else {
            q += 0.03 + 0.35 * existing_prod[pr as usize];
        }
    }
    q
}

#[inline]
fn expansion_score(state: &ColonistState, p: usize, prod: &[f32; 5], ports: u8) -> f32 {
    let setts_left = state.setts_left[p];
    if setts_left == 0 {
        return 0.0;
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

    // 1-road-away buildable intersections (strictly skipping enemy-occupied pass-throughs).
    let opp_buildings = state.buildings_mask(1 - p);
    let occupied_roads = state.roads[0] | state.roads[1];
    let mut one_road_mask = 0u64;
    let mut zn = zero_nodes & !opp_buildings;
    while zn != 0 {
        let nid = zn.trailing_zeros() as usize;
        zn &= zn - 1;
        let deg = NODE_DEGREE[nid] as usize;
        for i in 0..deg {
            let nb = NODE_NEIGHBORS[nid][i] as usize;
            let nb_bit = 1u64 << nb;
            if (zero_nodes & nb_bit) != 0 {
                continue;
            }
            let eid = NODE_EDGES[nid][i];
            if (occupied_roads & (1u128 << eid)) != 0 {
                continue;
            }
            if (state.board_buildable & nb_bit) != 0 {
                one_road_mask |= nb_bit;
            }
        }
    }

    let mut best_1 = 0.0f32;
    let mut m1 = one_road_mask;
    while m1 != 0 {
        let nid = m1.trailing_zeros() as usize;
        m1 &= m1 - 1;
        let q = node_quality(state, nid, prod, ports);
        if q > best_1 {
            best_1 = q;
        }
    }

    6.5 * best_0 + 3.5 * best_1 + 1.2 * (num_0.min(setts_left).min(3) as f32)
}

#[inline]
pub(crate) fn own_hand_readiness(state: &ColonistState, p: usize, ports: u8) -> f32 {
    if state.is_initial_build {
        return 0.0;
    }
    let has_city_target = state.settlements[p] != 0 && state.cities_left[p] > 0;
    let has_sett_target =
        state.setts_left[p] > 0 && (state.reachable_nodes_mask(p) & state.board_buildable) != 0;
    if !has_city_target && !has_sett_target {
        return 0.0;
    }

    let h = &state.hands[p];
    let base_rate = if (ports & (1u8 << 5)) != 0 { 3u8 } else { 4u8 };
    let mut rates = [base_rate; 5];
    for r in 0..5 {
        if (ports & (1u8 << r)) != 0 {
            rates[r] = 2;
        }
    }

    let mut best = 0.0f32;
    if has_city_target {
        let cost = [0u8, 0, 0, 2, 3];
        let mut missing = 0i32;
        let mut trades = 0i32;
        for r in 0..5 {
            if h[r] < cost[r] {
                missing += (cost[r] - h[r]) as i32;
            } else {
                trades += ((h[r] - cost[r]) / rates[r]) as i32;
            }
        }
        let prog = 1.0 - ((missing - trades).max(0) as f32) / 5.0;
        if prog > best {
            best = prog;
        }
    }
    if has_sett_target {
        let cost = [1u8, 1, 1, 1, 0];
        let mut missing = 0i32;
        let mut trades = 0i32;
        for r in 0..5 {
            if h[r] < cost[r] {
                missing += (cost[r] - h[r]) as i32;
            } else {
                trades += ((h[r] - cost[r]) / rates[r]) as i32;
            }
        }
        let prog = 1.0 - ((missing - trades).max(0) as f32) / 4.0;
        if prog > best {
            best = prog;
        }
    }
    best
}

/// Public unseen dev-card counts `[KNIGHT, YOP, MONO, RB, VP]` strictly from viewer `p`'s info.
#[inline]
pub fn public_unseen_dev_counts(state: &ColonistState, viewer: usize) -> [u8; 5] {
    let base = [14u8, 2, 2, 2, 5];
    let mut out = [0u8; 5];
    for d in 0..5 {
        let played = if d < 4 {
            state.devs_played[0][d] + state.devs_played[1][d]
        } else {
            0
        };
        let used = played + state.devs_in_hand[viewer][d];
        out[d] = base[d].saturating_sub(used);
    }
    out
}

/// Opening completion value (exact match to Python `_opening_completion_value`).
pub fn opening_completion_value(state: &ColonistState, p: usize) -> f32 {
    let mut score = leaf_value(state, p, false, None);
    score += setup_synergy(state, p);
    score -= setup_synergy(state, 1 - p);
    score
}

fn setup_synergy(state: &ColonistState, p: usize) -> f32 {
    let prod = state.effective_production(p, true);
    let ports = state.player_ports_mask(p);
    let port_relief = if (ports & (1u8 << 5)) != 0 { 0.65 } else { 1.0 };
    let mut syn = 0.0f32;
    if prod[WHEAT] <= 0.0 {
        syn -= 3.2 * port_relief;
    }
    if prod[ORE] <= 0.0 {
        syn -= 2.4 * port_relief;
    }
    if prod[WOOD] <= 0.0 || prod[BRICK] <= 0.0 {
        syn -= 0.9 * port_relief;
    }
    let mut num_mask = 0u16;
    let mut s = state.settlements[p];
    while s != 0 {
        let nid = s.trailing_zeros() as usize;
        s &= s - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            let num = state.tile_number[tid];
            if num >= 2 && num <= 12 {
                num_mask |= 1u16 << num;
            }
        }
    }
    syn += 0.35 * (num_mask.count_ones() as f32);
    syn
}

pub(crate) fn static_setup_score(state: &ColonistState, p: usize, nid: usize) -> f32 {
    let prod = state.effective_production(p, true);
    let ports = state.player_ports_mask(p);
    let is_second = state.settlements[p].count_ones() == 1;
    let tc = NODE_TILE_COUNT[nid] as usize;
    let mut score = 0.0f32;
    for i in 0..tc {
        let tid = NODE_TILES[nid][i] as usize;
        let res = state.tile_resource[tid];
        if res < 5 {
            let r = res as usize;
            let prob = number_probability(state.tile_number[tid]);
            let scarcity = if prod[r] <= 0.0 { 1.45 } else { 1.0 };
            score += prob * RES_WEIGHTS[r] * scarcity;
            if is_second {
                score += 0.015 * RES_WEIGHTS[r];
            }
        }
    }
    let pr = state.node_port[nid];
    if pr != NO_IDX && (ports & (1u8 << pr)) == 0 {
        if pr == PORT_3TO1 {
            score += 0.09;
        } else {
            let mut node_r = 0.0f32;
            for i in 0..tc {
                let tid = NODE_TILES[nid][i] as usize;
                if state.tile_resource[tid] == pr {
                    node_r += number_probability(state.tile_number[tid]);
                }
            }
            score += 0.04 + 0.55 * (prod[pr as usize] + node_r);
        }
    }
    score
}

pub(crate) fn best_initial_road_state(after_sett: &ColonistState, p: usize) -> ColonistState {
    let mut actions = Vec::with_capacity(4);
    generate_actions(after_sett, &mut actions);
    if actions.is_empty() {
        return *after_sett;
    }
    let mut dummy_rng = FastRng::new(1);
    if actions.len() == 1 {
        let mut s = *after_sett;
        apply_action(&mut s, actions[0], &mut dummy_rng);
        return s;
    }

    let prod = after_sett.effective_production(p, true);
    let ports = after_sett.player_ports_mask(p);
    let setts = after_sett.settlements[p];
    let mut best_a = actions[0];
    let mut best_q = f32::NEG_INFINITY;
    for &a in &actions {
        if let Action::BuildRoad(eid) = a {
            let (u, v) = EDGES[eid as usize];
            let far = if (setts & (1u64 << u)) != 0 {
                v as usize
            } else {
                u as usize
            };
            let deg = NODE_DEGREE[far] as usize;
            let mut max_nxt = 0.0f32;
            let mut open_cnt = 0u32;
            for i in 0..deg {
                let nxt = NODE_NEIGHBORS[far][i] as usize;
                if (after_sett.board_buildable & (1u64 << nxt)) != 0 {
                    open_cnt += 1;
                    let q = node_quality(after_sett, nxt, &prod, ports);
                    if q > max_nxt {
                        max_nxt = q;
                    }
                }
            }
            let sc = max_nxt + 0.02 * (open_cnt as f32);
            if sc > best_q {
                best_q = sc;
                best_a = a;
            }
        }
    }
    let mut out = *after_sett;
    apply_action(&mut out, best_a, &mut dummy_rng);
    out
}

fn opening_minimax(state: &ColonistState, root_p: usize, mut alpha: f32, mut beta: f32) -> f32 {
    if !state.is_initial_build || state.winner != NO_IDX {
        return opening_completion_value(state, root_p);
    }
    let acting = state.current_player as usize;
    let maximizing = acting == root_p;
    let mut actions = Vec::with_capacity(54);
    generate_actions(state, &mut actions);
    if actions.is_empty() {
        return opening_completion_value(state, root_p);
    }

    let mut dummy_rng = FastRng::new(1);
    if state.prompt == Prompt::BuildInitialRoad {
        let nxt = best_initial_road_state(state, acting);
        return opening_minimax(&nxt, root_p, alpha, beta);
    }

    let total_setts = (state.settlements[0].count_ones() + state.settlements[1].count_ones()) as usize;
    let k_limit = match 4usize.saturating_sub(total_setts) {
        4 => 6,
        3 => 6,
        2 => 7,
        _ => 10,
    };

    let mut scored: Vec<(f32, Action)> = actions
        .into_iter()
        .map(|a| {
            let nid = match a {
                Action::BuildSettlement(n) => n as usize,
                _ => 0,
            };
            (static_setup_score(state, acting, nid), a)
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    scored.truncate(k_limit);

    if maximizing {
        let mut best = f32::NEG_INFINITY;
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let after_road = best_initial_road_state(&nxt, acting);
            let val = opening_minimax(&after_road, root_p, alpha, beta);
            if val > best {
                best = val;
            }
            if best > alpha {
                alpha = best;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    } else {
        let mut best = f32::INFINITY;
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let after_road = best_initial_road_state(&nxt, acting);
            let val = opening_minimax(&after_road, root_p, alpha, beta);
            if val < best {
                best = val;
            }
            if best < beta {
                beta = best;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    }
}

/// Optimal global multi-card 7-discard.
pub(crate) fn best_discard_action(state: &ColonistState, p: usize, actions: &[Action]) -> Action {
    let k = state.discard_counts[p];
    if k <= 1 {
        let mut best_a = actions[0];
        let mut best_v = f32::NEG_INFINITY;
        let mut rng = FastRng::new(1);
        for &a in actions {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut rng);
            let v = leaf_value(&nxt, p, false, None);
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
                    let v = leaf_value(&sim, p, false, None);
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

/// Strictly hidden-info-safe robber placement score (matching Python `_score_public_robber_action`).
fn robber_action_score(state: &ColonistState, p: usize, action: Action) -> f32 {
    let (tid, victim) = match action {
        Action::MoveRobber(t, v) => (t as usize, v),
        _ => return f32::NEG_INFINITY,
    };
    let opp = 1 - p;
    let prob = number_probability(state.tile_number[tid]);
    let res = state.tile_resource[tid];
    let rw = if res < 5 { RES_WEIGHTS[res as usize] } else { 0.0 };

    let mut opp_blocked = 0.0f32;
    let mut own_blocked = 0.0f32;
    for &nid in TILE_NODES[tid].iter() {
        let bit = 1u64 << nid;
        if (state.settlements[opp] & bit) != 0 {
            opp_blocked += prob * rw;
        } else if (state.cities[opp] & bit) != 0 {
            opp_blocked += 2.0 * prob * rw;
        } else if (state.settlements[p] & bit) != 0 {
            own_blocked += prob * rw;
        } else if (state.cities[p] & bit) != 0 {
            own_blocked += 2.0 * prob * rw;
        }
    }

    let mut sim = *state;
    sim.robber_tile = tid as u8;
    sim.prompt = Prompt::PlayTurn;
    let mut s = leaf_value(&sim, p, false, None);
    s += 12.0 * opp_blocked - 16.0 * own_blocked;
    if victim != NO_IDX {
        // Expected steal value from public belief.
        let opp_tot = state.hand_total(opp) as f32;
        if opp_tot > 0.0 {
            s += 1.45;
        }
    }
    s
}

/// Score playing a Knight card (pre-roll or post-roll) strictly from public state.
fn score_public_knight(state: &ColonistState, p: usize, is_pre_roll: bool) -> f32 {
    let mut sim = *state;
    let mut dummy = FastRng::new(1);
    apply_action(&mut sim, Action::PlayKnight, &mut dummy);
    if sim.winner as usize == p || sim.actual_vp[p] >= sim.vps_to_win {
        return TERMINAL_WIN_SCORE;
    }
    let mut r_acts = Vec::with_capacity(20);
    generate_actions(&sim, &mut r_acts);
    let mut best_v = f32::NEG_INFINITY;
    for &ra in &r_acts {
        let (tid, victim) = match ra {
            Action::MoveRobber(t, v) => (t, v),
            _ => continue,
        };
        let mut after = sim;
        after.robber_tile = tid;
        after.prompt = Prompt::PlayTurn;
        let mut v = leaf_value(&after, p, !is_pre_roll, None);
        if victim != NO_IDX {
            v += 1.35;
        }
        if is_pre_roll && tile_has_player_building(state, state.robber_tile as usize, p) {
            // Bonus for unblocking own tile BEFORE rolling!
            let r_tid = state.robber_tile as usize;
            let prob = number_probability(state.tile_number[r_tid]);
            v += 8.0 * prob;
        }
        if v > best_v {
            best_v = v;
        }
    }
    best_v
}

/// Exact public-belief Monopoly EV (never peeks at opponent hidden hand!).
fn score_public_monopoly(
    state: &ColonistState,
    p: usize,
    res: u8,
    cached_p7: Option<f32>,
) -> f32 {
    let opp = 1 - p;
    let exp_steal = state.belief.expected[opp][res as usize];
    if exp_steal < 1.0 {
        return f32::NEG_INFINITY;
    }
    let mut sim = *state;
    sim.devs_in_hand[p][DEV_MONOPOLY] -= 1;
    sim.has_played_dev[p] = true;
    sim.devs_played[p][DEV_MONOPOLY] += 1;
    let gain = exp_steal.round() as u8;
    sim.hands[p][res as usize] = sim.hands[p][res as usize].saturating_add(gain);
    // Reduce opponent public card count estimate.
    let mut opp_rem = gain;
    for r in 0..5 {
        let take = sim.hands[opp][r].min(opp_rem);
        sim.hands[opp][r] -= take;
        opp_rem -= take;
    }
    leaf_value(&sim, p, true, cached_p7) + 0.55 * exp_steal
}

/// Exact public-unseen expected value of buying a development card.
fn eval_buy_dev_ev(state: &ColonistState, p: usize, cached_p7: Option<f32>) -> f32 {
    let unseen = public_unseen_dev_counts(state, p);
    let total: f32 = unseen.iter().map(|&c| c as f32).sum();
    if total <= 0.0 {
        return f32::NEG_INFINITY;
    }

    let mut base = *state;
    base.hands[p][SHEEP] -= 1;
    base.hands[p][WHEAT] -= 1;
    base.hands[p][ORE] -= 1;
    base.bank[SHEEP] += 1;
    base.bank[WHEAT] += 1;
    base.bank[ORE] += 1;

    let mut ev = 0.0f32;
    for d in 0..5 {
        if unseen[d] == 0 {
            continue;
        }
        let prob = (unseen[d] as f32) / total;
        let val = if d == DEV_VP && base.actual_vp[p] + 1 >= base.vps_to_win {
            CHANCE_WIN_UTILITY
        } else {
            let mut s = base;
            s.devs_in_hand[p][d] += 1;
            if d == DEV_VP {
                s.actual_vp[p] += 1;
            }
            leaf_value(&s, p, true, cached_p7)
        };
        ev += prob * val;
    }
    ev
}

#[inline]
pub(crate) fn is_deterministic_beam_action(a: Action) -> bool {
    matches!(
        a,
        Action::BuildSettlement(_)
            | Action::BuildRoad(_)
            | Action::BuildCity(_)
            | Action::MaritimeTrade(_, _, _)
            | Action::PlayYearOfPlenty(_, _)
            | Action::PlayRoadBuilding
    )
}

/// Candidate end-of-turn plan discovered by the same-turn beam search.
#[derive(Clone, Copy)]
pub struct CandidatePlan {
    pub static_score: f32,
    pub first_action: Action,
    /// Post-action state ready for multi-turn rollouts (after `EndTurn` for deterministic plans,
    /// or right before stochastic execution for `BuyDevCard`/`PlayKnight`/`PlayMonopoly`).
    pub rollout_state: ColonistState,
    pub is_stochastic_root: bool,
}

/// Fast 64-bit same-turn transposition key (deduplicates identical board/hand states in beam).
#[inline]
pub(crate) fn turn_transposition_key(st: &ColonistState, p: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let hand_pack = (st.hands[p][0] as u64)
        | ((st.hands[p][1] as u64) << 8)
        | ((st.hands[p][2] as u64) << 16)
        | ((st.hands[p][3] as u64) << 24)
        | ((st.hands[p][4] as u64) << 32)
        | ((st.is_road_building as u64) << 40)
        | ((st.free_roads_left as u64) << 44)
        | ((st.has_played_dev[p] as u64) << 48);
    mix(&mut h, hand_pack);
    mix(&mut h, st.settlements[p]);
    mix(&mut h, st.cities[p]);
    mix(&mut h, st.roads[p] as u64);
    mix(&mut h, (st.roads[p] >> 64) as u64);
    let dev_pack = (st.devs_in_hand[p][0] as u64)
        | ((st.devs_in_hand[p][1] as u64) << 8)
        | ((st.devs_in_hand[p][2] as u64) << 16)
        | ((st.devs_in_hand[p][3] as u64) << 24)
        | ((st.devs_in_hand[p][4] as u64) << 32);
    mix(&mut h, dev_pack);
    h
}

/// Collect the top-K distinct end-of-turn plans (by `first_action`) on a post-roll `PLAY_TURN`.
pub fn collect_top_k_plans(
    state: &ColonistState,
    beam_width: usize,
    max_depth: usize,
    top_k: usize,
) -> (Option<Action>, Vec<CandidatePlan>) {
    let mut actions = Vec::with_capacity(64);
    generate_actions(state, &mut actions);
    let p = state.current_player as usize;
    let opp = 1 - p;
    let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
    let mut dummy_rng = FastRng::new(1);

    // Best end-of-turn plan per distinct `first_action`.
    let mut best_by_root: Vec<CandidatePlan> = Vec::with_capacity(24);
    let mut record_plan = |plan: CandidatePlan| {
        for existing in &mut best_by_root {
            if existing.first_action == plan.first_action {
                if plan.static_score > existing.static_score {
                    *existing = plan;
                }
                return;
            }
        }
        best_by_root.push(plan);
    };

    // Baseline: EndTurn immediately (only legal when not mid-RoadBuilding).
    let base_frontier_v = if !state.is_road_building {
        let mut end_st = *state;
        apply_action(&mut end_st, Action::EndTurn, &mut dummy_rng);
        let base_end_v = leaf_value(&end_st, p, true, cached_p7);
        record_plan(CandidatePlan {
            static_score: base_end_v,
            first_action: Action::EndTurn,
            rollout_state: end_st,
            is_stochastic_root: false,
        });
        base_end_v
    } else {
        leaf_value(state, p, false, cached_p7)
    };

    // Special / stochastic root actions.
    for &a in &actions {
        match a {
            Action::BuyDevCard => {
                let v = eval_buy_dev_ev(state, p, cached_p7);
                record_plan(CandidatePlan {
                    static_score: v,
                    first_action: a,
                    rollout_state: *state,
                    is_stochastic_root: true,
                });
            }
            Action::PlayKnight => {
                let v = score_public_knight(state, p, false);
                if v >= TERMINAL_WIN_SCORE {
                    return (Some(a), best_by_root);
                }
                record_plan(CandidatePlan {
                    static_score: v,
                    first_action: a,
                    rollout_state: *state,
                    is_stochastic_root: true,
                });
            }
            Action::PlayMonopoly(res) => {
                let v = score_public_monopoly(state, p, res, cached_p7);
                if v > f32::NEG_INFINITY {
                    record_plan(CandidatePlan {
                        static_score: v,
                        first_action: a,
                        rollout_state: *state,
                        is_stochastic_root: true,
                    });
                }
            }
            _ => {}
        }
    }

    // Deterministic multi-ply beam search with anti-trade-cycle `sold_mask`.
    // Beam item: `(rank_score, first_action, state, sold_mask)`.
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
                if a == Action::BuyDevCard && root_opt.is_some() {
                    let v = eval_buy_dev_ev(cur, p, cached_p7);
                    let ra = root_opt.unwrap();
                    record_plan(CandidatePlan {
                        static_score: v,
                        first_action: ra,
                        rollout_state: *cur,
                        is_stochastic_root: true,
                    });
                    continue;
                }
                if !is_deterministic_beam_action(a) {
                    continue;
                }
                let mut new_sold = sold_mask;
                if let Action::MaritimeTrade(give, _, ask) = a {
                    // Prevent ping-pong trading back a resource we already sold this turn.
                    if (sold_mask & (1u8 << ask)) != 0 {
                        continue;
                    }
                    new_sold |= 1u8 << give;
                }

                let mut nxt = *cur;
                apply_action(&mut nxt, a, &mut dummy_rng);
                let ra = root_opt.unwrap_or(a);

                if nxt.winner as usize == p || nxt.actual_vp[p] >= nxt.vps_to_win {
                    return (Some(ra), best_by_root);
                }

                if !nxt.is_road_building {
                    let mut after_end = nxt;
                    apply_action(&mut after_end, Action::EndTurn, &mut dummy_rng);
                    let end_v = leaf_value(&after_end, p, true, cached_p7);
                    record_plan(CandidatePlan {
                        static_score: end_v,
                        first_action: ra,
                        rollout_state: after_end,
                        is_stochastic_root: false,
                    });
                    let rank_v = if nxt.hand_total(p) <= nxt.discard_limit {
                        end_v
                    } else {
                        leaf_value(&nxt, p, false, cached_p7)
                    };
                    next_frontier.push((rank_v, Some(ra), nxt, new_sold));
                } else {
                    // Mid-RoadBuilding: keep expanding free roads without scoring as end-of-turn!
                    let rank_v = leaf_value(&nxt, p, false, cached_p7) + 4.0;
                    next_frontier.push((rank_v, Some(ra), nxt, new_sold));
                }
            }
        }
        next_frontier.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        next_frontier.truncate(beam_width);
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    drop(record_plan);
    if best_by_root.is_empty() {
        for &a in &actions {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let v = if nxt.winner as usize == p || nxt.actual_vp[p] >= nxt.vps_to_win {
                TERMINAL_WIN_SCORE
            } else {
                leaf_value(&nxt, p, false, cached_p7)
            };
            best_by_root.push(CandidatePlan {
                static_score: v,
                first_action: a,
                rollout_state: nxt,
                is_stochastic_root: false,
            });
        }
    }

    best_by_root.sort_by(|a, b| b.static_score.partial_cmp(&a.static_score).unwrap());
    best_by_root.truncate(top_k);
    (None, best_by_root)
}

/// Strictly hidden-info-safe same-turn beam planner (exact Rust port of `ColonistPlannerPlayer P`).
pub fn choose_planner_action(
    state: &ColonistState,
    beam_width: usize,
    max_depth: usize,
) -> Action {
    let mut actions = Vec::with_capacity(64);
    generate_actions(state, &mut actions);
    if actions.len() <= 1 {
        return actions.first().copied().unwrap_or(Action::EndTurn);
    }

    let p = state.current_player as usize;

    // 1. Initial setup: 4-ply snake-draft alpha-beta minimax.
    if state.is_initial_build {
        if state.prompt == Prompt::BuildInitialRoad {
            let mut best_a = actions[0];
            let mut best_v = f32::NEG_INFINITY;
            let mut alpha = f32::NEG_INFINITY;
            let mut dummy = FastRng::new(1);
            for &a in &actions {
                let mut child = *state;
                apply_action(&mut child, a, &mut dummy);
                let v = opening_minimax(&child, p, alpha, f32::INFINITY);
                if v > best_v {
                    best_v = v;
                    best_a = a;
                }
                if best_v > alpha {
                    alpha = best_v;
                }
            }
            return best_a;
        }
        let total_setts =
            (state.settlements[0].count_ones() + state.settlements[1].count_ones()) as usize;
        let k_limit = match 4usize.saturating_sub(total_setts) {
            4 => 6,
            3 => 6,
            2 => 7,
            _ => 10,
        };
        let mut scored: Vec<(f32, Action)> = actions
            .iter()
            .map(|&a| {
                let nid = match a {
                    Action::BuildSettlement(n) => n as usize,
                    _ => 0,
                };
                (static_setup_score(state, p, nid), a)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        scored.truncate(k_limit);

        let mut best_a = scored[0].1;
        let mut best_v = f32::NEG_INFINITY;
        let mut alpha = f32::NEG_INFINITY;
        let mut dummy_rng = FastRng::new(1);
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let after_road = best_initial_road_state(&nxt, p);
            let v = opening_minimax(&after_road, p, alpha, f32::INFINITY);
            if v > best_v {
                best_v = v;
                best_a = a;
            }
            if best_v > alpha {
                alpha = best_v;
            }
        }
        return best_a;
    }

    // 2. Discard prompt.
    if state.prompt == Prompt::Discard {
        return best_discard_action(state, p, &actions);
    }

    // 3. Move robber prompt.
    if state.prompt == Prompt::MoveRobber {
        let mut best_a = actions[0];
        let mut best_v = f32::NEG_INFINITY;
        for &a in &actions {
            let v = robber_action_score(state, p, a);
            if v > best_v {
                best_v = v;
                best_a = a;
            }
        }
        return best_a;
    }

    // 4. Mid-RoadBuilding free road choice.
    if state.is_road_building {
        let mut best_a = actions[0];
        let mut best_v = f32::NEG_INFINITY;
        let mut dummy = FastRng::new(1);
        for &a in &actions {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy);
            let v = leaf_value(&nxt, p, false, None);
            if v > best_v {
                best_v = v;
                best_a = a;
            }
        }
        return best_a;
    }

    // 5. Pre-roll PLAY_TURN: Roll vs Knight.
    if !state.has_rolled[p] {
        let baseline = leaf_value(state, p, false, None);
        if actions.contains(&Action::PlayKnight) {
            let ks = score_public_knight(state, p, true);
            if ks > baseline {
                return Action::PlayKnight;
            }
        }
        return Action::Roll;
    }

    // 6. Post-roll PLAY_TURN: same-turn beam planner.
    let (immediate_win, plans) = collect_top_k_plans(state, beam_width, max_depth, 1);
    if let Some(win_a) = immediate_win {
        return win_a;
    }
    plans
        .first()
        .map(|pl| pl.first_action)
        .unwrap_or(Action::EndTurn)
}

/// Configuration for Stage-1 Rust CRN belief-sampled multi-turn rollout search.
#[derive(Clone, Copy, Debug)]
pub struct RolloutConfig {
    pub beam_width: usize,
    pub max_depth: usize,
    pub top_k_midgame: usize,
    pub close_margin: f32,
    pub num_rollouts: usize,
    pub max_turns_ahead: u16,
    pub prior_weight: f32,
    pub use_beam_in_rollout: bool,
    pub rollout_openings: bool,
    pub opening_rollouts: usize,
    pub rollout_robber: bool,
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            beam_width: 10,
            max_depth: 4,
            top_k_midgame: 4,
            close_margin: 6.0,
            num_rollouts: 24,
            max_turns_ahead: 12,
            prior_weight: 0.25,
            use_beam_in_rollout: false,
            rollout_openings: false,
            opening_rollouts: 24,
            rollout_robber: false,
        }
    }
}

/// Stage-1 Multi-Turn CRN Belief-Sampled Rollout Planner (strictly hidden-info-safe!).
pub fn choose_rollout_action(state: &ColonistState, cfg: RolloutConfig, decision_seed: u64) -> Action {
    let mut actions = Vec::with_capacity(64);
    generate_actions(state, &mut actions);
    if actions.len() <= 1 {
        return actions.first().copied().unwrap_or(Action::EndTurn);
    }

    let p = state.current_player as usize;

    // 1. Optional CRN full-game rollouts for initial settlements!
    if state.is_initial_build && state.prompt == Prompt::BuildInitialSettlement && cfg.rollout_openings {
        let total_setts =
            (state.settlements[0].count_ones() + state.settlements[1].count_ones()) as usize;
        let k_limit = match 4usize.saturating_sub(total_setts) {
            4 => 6,
            3 => 6,
            2 => 6,
            _ => 8,
        };
        let mut scored: Vec<(f32, Action)> = actions
            .iter()
            .map(|&a| {
                let nid = match a {
                    Action::BuildSettlement(n) => n as usize,
                    _ => 0,
                };
                (static_setup_score(state, p, nid), a)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        scored.truncate(k_limit);

        let mut dummy = FastRng::new(1);
        let mut cands: Vec<(Action, f32, ColonistState)> = Vec::with_capacity(scored.len());
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy);
            let after_road = best_initial_road_state(&nxt, p);
            let mm_val = opening_minimax(&after_road, p, f32::NEG_INFINITY, f32::INFINITY);
            cands.push((a, mm_val, after_road));
        }
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        cands.truncate(4);

        let mut best_a = cands[0].0;
        let mut best_tot = f32::NEG_INFINITY;
        for (a, mm_val, start_st) in cands {
            // Common Random Numbers across all opening candidates!
            let (win_p, _) = evaluate_belief_rollouts(
                &start_st,
                p,
                cfg.opening_rollouts,
                220, // full game!
                decision_seed,
                cfg.use_beam_in_rollout,
            );
            let comb = 30.0 * (win_p - 0.5) + cfg.prior_weight * mm_val;
            if comb > best_tot {
                best_tot = comb;
                best_a = a;
            }
        }
        return best_a;
    }

    // 2. Optional CRN belief rollouts for robber placement!
    if !state.is_initial_build && state.prompt == Prompt::MoveRobber && cfg.rollout_robber {
        let mut scored: Vec<(f32, Action)> = actions
            .iter()
            .map(|&a| (robber_action_score(state, p, a), a))
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        scored.truncate(3);
        if scored.len() >= 2 && (scored[0].0 - scored[1].0) < cfg.close_margin {
            let mut best_a = scored[0].1;
            let mut best_tot = f32::NEG_INFINITY;
            for &(sc, a) in &scored {
                let mut sum_val = 0.0f64;
                for r in 0..cfg.num_rollouts {
                    let rseed = decision_seed
                        .wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut rng = FastRng::new(rseed);
                    let mut sim = state.determinize_for_viewer(p, &mut rng);
                    apply_action(&mut sim, a, &mut rng);
                    sum_val += run_single_rollout_value(
                        &mut sim,
                        p,
                        cfg.max_turns_ahead,
                        &mut rng,
                        cfg.use_beam_in_rollout,
                    );
                }
                let mean_v = (sum_val / (cfg.num_rollouts.max(1) as f64)) as f32;
                let comb = mean_v + cfg.prior_weight * sc;
                if comb > best_tot {
                    best_tot = comb;
                    best_a = a;
                }
            }
            return best_a;
        }
        return scored[0].1;
    }

    // Non-post-roll phases delegate to exact P.
    if state.is_initial_build
        || state.prompt != Prompt::PlayTurn
        || state.is_road_building
        || !state.has_rolled[p]
    {
        return choose_planner_action(state, cfg.beam_width, cfg.max_depth);
    }

    // 3. Post-roll PLAY_TURN: top-K beam plans + CRN multi-turn belief rollouts on close calls!
    let (immediate_win, plans) =
        collect_top_k_plans(state, cfg.beam_width, cfg.max_depth, cfg.top_k_midgame);
    if let Some(win_a) = immediate_win {
        return win_a;
    }
    if plans.len() <= 1 || cfg.num_rollouts == 0 {
        return plans
            .first()
            .map(|pl| pl.first_action)
            .unwrap_or(Action::EndTurn);
    }
    // Only spend rollout budget when the #2 plan is genuinely competitive!
    let top_static = plans[0].static_score;
    if (top_static - plans[1].static_score) > cfg.close_margin {
        return plans[0].first_action;
    }

    // Filter plans within `close_margin` of the best static plan.
    let active_plans: Vec<&CandidatePlan> = plans
        .iter()
        .filter(|pl| (top_static - pl.static_score) <= cfg.close_margin)
        .collect();

    let mut scores = vec![0.0f64; active_plans.len()];
    // Common Random Numbers (CRN): rollout `r` uses the EXACT SAME opponent determinization seed
    // and dice/dev stream across every candidate plan!
    for r in 0..cfg.num_rollouts {
        let rseed = decision_seed.wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for (idx, pl) in active_plans.iter().enumerate() {
            let mut rng = FastRng::new(rseed);
            let mut sim = pl.rollout_state.determinize_for_viewer(p, &mut rng);
            if pl.is_stochastic_root {
                // Execute the stochastic root action (BuyDevCard / Knight / Monopoly) on the
                // determinized state, then continue the rest of the turn!
                apply_action(&mut sim, pl.first_action, &mut rng);
            }
            scores[idx] += run_single_rollout_value(
                &mut sim,
                p,
                cfg.max_turns_ahead,
                &mut rng,
                cfg.use_beam_in_rollout,
            );
        }
    }

    let n = cfg.num_rollouts as f64;
    let mut best_idx = 0usize;
    let mut best_comb = f32::NEG_INFINITY;
    for (idx, pl) in active_plans.iter().enumerate() {
        let roll_v = (scores[idx] / n) as f32;
        // Blend CRN multi-turn rollout score with static leaf prior (on same ~VP-point scale).
        let comb = roll_v + cfg.prior_weight * (pl.static_score - top_static);
        if comb > best_comb {
            best_comb = comb;
            best_idx = idx;
        }
    }
    active_plans[best_idx].first_action
}

/// Run one rollout from `sim` for up to `max_turns_ahead` turns, returning value on leaf scale.
#[inline]
fn run_single_rollout_value(
    sim: &mut ColonistState,
    viewer: usize,
    max_turns_ahead: u16,
    rng: &mut FastRng,
    use_beam: bool,
) -> f64 {
    let target_turn = sim.num_turns.saturating_add(max_turns_ahead);
    let mut steps = 0u32;
    while sim.winner == NO_IDX && sim.num_turns < target_turn && steps < 600 {
        let a = if use_beam {
            choose_planner_action(sim, 4, 2)
        } else {
            choose_fast_rollout_action(sim)
        };
        apply_action(sim, a, rng);
        steps += 1;
    }
    if sim.winner != NO_IDX {
        if sim.winner as usize == viewer {
            45.0
        } else {
            -45.0
        }
    } else {
        // Clamp leaf value softly so extreme outlier rolls don't dominate CRN average.
        let lv = leaf_value(sim, viewer, true, None) as f64;
        lv.clamp(-40.0, 40.0)
    }
}

/// Ultra-fast 1-ply greedy policy for multi-turn rollouts (~4 microseconds/decision).
pub fn choose_fast_rollout_action(state: &ColonistState) -> Action {
    let mut actions = Vec::with_capacity(64);
    generate_actions(state, &mut actions);
    if actions.len() <= 1 {
        return actions.first().copied().unwrap_or(Action::EndTurn);
    }
    let p = state.current_player as usize;

    if state.is_initial_build {
        if state.prompt == Prompt::BuildInitialRoad {
            let after = best_initial_road_state(state, p);
            let added = after.roads[p] ^ state.roads[p];
            if added != 0 {
                return Action::BuildRoad(added.trailing_zeros() as u8);
            }
            return actions[0];
        }
        return *actions
            .iter()
            .max_by(|&&a, &&b| {
                let na = match a {
                    Action::BuildSettlement(n) => n as usize,
                    _ => 0,
                };
                let nb = match b {
                    Action::BuildSettlement(n) => n as usize,
                    _ => 0,
                };
                static_setup_score(state, p, na)
                    .partial_cmp(&static_setup_score(state, p, nb))
                    .unwrap()
            })
            .unwrap();
    }

    if state.prompt == Prompt::Discard {
        return best_discard_action(state, p, &actions);
    }
    if state.prompt == Prompt::MoveRobber {
        return *actions
            .iter()
            .max_by(|&&a, &&b| {
                robber_action_score(state, p, a)
                    .partial_cmp(&robber_action_score(state, p, b))
                    .unwrap()
            })
            .unwrap();
    }
    if !state.has_rolled[p] {
        return Action::Roll;
    }

    let mut best_a = Action::EndTurn;
    let mut best_v = if state.is_road_building {
        f32::NEG_INFINITY
    } else {
        leaf_value(state, p, true, None)
    };
    let mut dummy = FastRng::new(1);
    for &a in &actions {
        if a == Action::EndTurn {
            continue;
        }
        let v = if a == Action::BuyDevCard {
            eval_buy_dev_ev(state, p, None)
        } else if is_deterministic_beam_action(a) {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy);
            if nxt.winner as usize == p {
                return a;
            }
            leaf_value(&nxt, p, !nxt.is_road_building, None)
        } else {
            continue;
        };
        if v > best_v {
            best_v = v;
            best_a = a;
        }
    }
    best_a
}

/// Play a full Colonist 1v1 game in pure Rust with the planner (`beam_width`, `max_depth`).
pub fn play_planner_game(seed: u64, beam_width: usize, max_depth: usize) -> (u8, u8, u8, u16) {
    let mut state = ColonistState::new(seed);
    let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(1));
    let mut ticks = 0u32;
    while state.winner == NO_IDX && ticks < 2500 {
        let a = choose_planner_action(&state, beam_width, max_depth);
        apply_action(&mut state, a, &mut rng);
        ticks += 1;
    }
    (state.winner, state.actual_vp[0], state.actual_vp[1], state.num_turns)
}

/// Play one mirrored pair of Stage-1 Rollout Planner vs Baseline `P` on the exact same board/dice!
pub fn play_rollout_vs_p_pair(
    seed: u64,
    cfg: RolloutConfig,
) -> (u8, u8, i32, i32) {
    let play_one = |cand_seat: usize| -> (u8, i32) {
        let mut st = ColonistState::new(seed);
        let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(1));
        let mut ticks = 0u32;
        while st.winner == NO_IDX && ticks < 2500 {
            let a = if st.current_player as usize == cand_seat {
                let dseed = seed
                    .wrapping_mul(1315423911)
                    .wrapping_add((ticks as u64) * 2654435761);
                choose_rollout_action(&st, cfg, dseed)
            } else {
                choose_planner_action(&st, cfg.beam_width, cfg.max_depth)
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

/// Strictly hidden-info-safe belief-sampled multi-turn rollout evaluation from `state`
/// for `viewer` (`0` or `1`).
pub fn evaluate_belief_rollouts(
    state: &ColonistState,
    viewer: usize,
    num_rollouts: usize,
    max_turns_ahead: u16,
    seed: u64,
    use_beam_rollout: bool,
) -> (f32, f32) {
    let mut win_sum = 0.0f64;
    let mut score_sum = 0.0f64;
    let start_turn = state.num_turns;
    let target_turn = start_turn.saturating_add(max_turns_ahead);

    for r in 0..num_rollouts {
        let mut rng = FastRng::new(
            seed.wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let mut sim = state.determinize_for_viewer(viewer, &mut rng);
        let mut steps = 0u32;
        while sim.winner == NO_IDX && sim.num_turns < target_turn && steps < 1200 {
            let a = if use_beam_rollout {
                choose_planner_action(&sim, 4, 2)
            } else {
                choose_fast_rollout_action(&sim)
            };
            apply_action(&mut sim, a, &mut rng);
            steps += 1;
        }
        if sim.winner != NO_IDX {
            if sim.winner as usize == viewer {
                win_sum += 1.0;
                score_sum += 45.0;
            } else {
                score_sum -= 45.0;
            }
        } else {
            let lv = leaf_value(&sim, viewer, true, None) as f64;
            let p_win = 1.0 / (1.0 + (-lv / 22.0).exp());
            win_sum += p_win;
            score_sum += lv.clamp(-40.0, 40.0);
        }
    }

    let n = num_rollouts.max(1) as f64;
    ((win_sum / n) as f32, (score_sum / n) as f32)
}

/// Exact 11-dice 2-ply expectimax value of an end-of-turn state (where it is `opp`'s turn to roll).
/// Zero Monte Carlo variance, strictly hidden-info-safe!
fn exact_opponent_turn_expectimax(
    end_state: &ColonistState,
    viewer: usize,
    opp_beam: usize,
    opp_depth: usize,
) -> f32 {
    if end_state.winner != NO_IDX {
        return if end_state.winner as usize == viewer {
            TERMINAL_WIN_SCORE
        } else {
            -TERMINAL_WIN_SCORE
        };
    }
    let opp = 1 - viewer;
    let base = end_state.determinize_expected_for_viewer(viewer);
    let weights = base.dice.weights_for_player(opp);
    let sum_w: f64 = weights.iter().sum();
    if sum_w <= 0.0 {
        return leaf_value(&base, viewer, true, None);
    }

    let mut ev = 0.0f64;
    let mut dummy_rng = FastRng::new(777);

    for idx in 0..11 {
        let prob = weights[idx] / sum_w;
        if prob <= 1e-6 {
            continue;
        }
        let total = (idx as u8) + 2;
        let mut sim = base;
        apply_action_with_outcome(
            &mut sim,
            Action::Roll,
            &mut dummy_rng,
            ForcedOutcome {
                roll_total: Some(total),
                dev_card: None,
                robbed_resource: None,
            },
        );

        // Resolve discards deterministically (viewer uses exact optimal discard; opp uses optimal).
        let mut guard = 0u8;
        while sim.prompt == Prompt::Discard && sim.winner == NO_IDX && guard < 30 {
            let a = choose_planner_action(&sim, 4, 1);
            apply_action(&mut sim, a, &mut dummy_rng);
            guard += 1;
        }

        // Resolve opponent robber placement deterministically (average stolen card value, no RNG).
        if sim.prompt == Prompt::MoveRobber && sim.winner == NO_IDX {
            let ra = choose_planner_action(&sim, 4, 1);
            // Pick viewer's median/most-abundant card deterministically if stealing (no random noise).
            let forced_rob = match ra {
                Action::MoveRobber(_, v) if v != NO_IDX => {
                    let h = sim.hands[viewer];
                    let best_r = (0..5).max_by_key(|&r| h[r]).unwrap_or(0) as u8;
                    if h[best_r as usize] > 0 {
                        Some(best_r)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            apply_action_with_outcome(
                &mut sim,
                ra,
                &mut dummy_rng,
                ForcedOutcome {
                    roll_total: None,
                    dev_card: None,
                    robbed_resource: forced_rob,
                },
            );
        }

        // Let opponent play out their full turn using `opp_beam`, `opp_depth` (skipping stochastic
        // buy-dev draw RNG by scoring BuyDevCard via expected value / stopping on EndTurn).
        let mut steps = 0u8;
        while sim.winner == NO_IDX && sim.current_player as usize == opp && steps < 10 {
            let a = choose_planner_action(&sim, opp_beam, opp_depth);
            if a == Action::EndTurn {
                apply_action(&mut sim, a, &mut dummy_rng);
                break;
            }
            if a == Action::BuyDevCard {
                // Deduct cost and give opponent a non-VP dev card placeholder (strictly public).
                sim.hands[opp][SHEEP] -= 1;
                sim.hands[opp][WHEAT] -= 1;
                sim.hands[opp][ORE] -= 1;
                sim.bank[SHEEP] += 1;
                sim.bank[WHEAT] += 1;
                sim.bank[ORE] += 1;
                sim.devs_in_hand[opp][DEV_KNIGHT] += 1;
                sim.dev_deck_len = sim.dev_deck_len.saturating_sub(1);
                steps += 1;
                continue;
            }
            apply_action(&mut sim, a, &mut dummy_rng);
            steps += 1;
        }

        // Terminal win/loss scaled to realistic finite utility inside expectation so a 1/36 roll
        // doesn't drown everything with 1_000_000.0 unless unavoidable!
        let val = if sim.winner != NO_IDX {
            if sim.winner as usize == viewer {
                250.0
            } else {
                -250.0
            }
        } else {
            // Note: it is now viewer's turn to roll (is_end_of_turn = false -> no double discard penalty!).
            leaf_value(&sim, viewer, false, None) as f64
        };
        ev += prob * val;
    }

    ev as f32
}

/// Zero-noise Exact 11-Dice 2-Ply Expectimax Planner over `P`'s top-K beam plans!
pub fn choose_expectimax_action(
    state: &ColonistState,
    top_k: usize,
    close_margin: f32,
    opp_beam: usize,
    opp_depth: usize,
    blend_expectimax: f32,
) -> Action {
    let mut actions = Vec::with_capacity(64);
    generate_actions(state, &mut actions);
    if actions.len() <= 1 {
        return actions.first().copied().unwrap_or(Action::EndTurn);
    }
    let p = state.current_player as usize;
    if state.is_initial_build
        || state.prompt != Prompt::PlayTurn
        || state.is_road_building
        || !state.has_rolled[p]
    {
        return choose_planner_action(state, 10, 4);
    }

    let (immediate_win, plans) = collect_top_k_plans(state, 10, 4, top_k);
    if let Some(win_a) = immediate_win {
        return win_a;
    }
    if plans.len() <= 1 {
        return plans.first().map(|pl| pl.first_action).unwrap_or(Action::EndTurn);
    }

    let top_static = plans[0].static_score;
    if (top_static - plans[1].static_score) > close_margin {
        return plans[0].first_action;
    }

    let mut best_a = plans[0].first_action;
    let mut best_comb = f32::NEG_INFINITY;
    let mut dummy = FastRng::new(1);

    for pl in &plans {
        if (top_static - pl.static_score) > close_margin {
            break;
        }
        let exp_v = if !pl.is_stochastic_root {
            exact_opponent_turn_expectimax(&pl.rollout_state, p, opp_beam, opp_depth)
        } else if pl.first_action == Action::BuyDevCard {
            // Exact unseen dev-card expectation -> then opponent's 11-dice turn!
            let unseen = public_unseen_dev_counts(&pl.rollout_state, p);
            let tot: f32 = unseen.iter().map(|&c| c as f32).sum();
            if tot <= 0.0 {
                pl.static_score
            } else {
                let mut base = pl.rollout_state;
                base.hands[p][SHEEP] -= 1;
                base.hands[p][WHEAT] -= 1;
                base.hands[p][ORE] -= 1;
                base.bank[SHEEP] += 1;
                base.bank[WHEAT] += 1;
                base.bank[ORE] += 1;
                apply_action(&mut base, Action::EndTurn, &mut dummy);
                // Opponent's turn does not depend on which hidden dev card we just drew (cannot play same turn)!
                // Only add the expected value of the drawn card to the post-opponent-turn score!
                let base_exp = exact_opponent_turn_expectimax(&base, p, opp_beam, opp_depth);
                let vp_w = 10.0 + 1.5 * ((base.actual_vp[p].max(base.visible_vp[1 - p]).saturating_sub(10)) as f32);
                let rb_w = if base.roads_left[p] >= 2 { 2.4 } else if base.roads_left[p] == 1 { 1.2 } else { 0.0 };
                let deltas = [1.9f32, 2.9, 2.8, rb_w, vp_w];
                let mut card_ev = 0.0f32;
                for d in 0..5 {
                    if unseen[d] > 0 {
                        let prob = (unseen[d] as f32) / tot;
                        if d == DEV_VP && base.actual_vp[p] + 1 >= base.vps_to_win {
                            card_ev += prob * CHANCE_WIN_UTILITY;
                        } else {
                            card_ev += prob * deltas[d];
                        }
                    }
                }
                base_exp + card_ev
            }
        } else {
            // For Knight / Monopoly root plans, keep their calibrated static EV delta relative to top.
            let mut end_st = *state;
            apply_action(&mut end_st, Action::EndTurn, &mut dummy);
            let base_exp = exact_opponent_turn_expectimax(&end_st, p, opp_beam, opp_depth);
            let base_stat = leaf_value(&end_st, p, true, None);
            base_exp + (pl.static_score - base_stat)
        };

        let comb = blend_expectimax * exp_v + (1.0 - blend_expectimax) * pl.static_score;
        if comb > best_comb {
            best_comb = comb;
            best_a = pl.first_action;
        }
    }

    best_a
}

/// Opening completion value using `LeafParams`.
pub fn opening_completion_value_params(state: &ColonistState, p: usize, params: &LeafParams) -> f32 {
    let mut score = leaf_value_params(state, p, false, None, params);
    score += setup_synergy_params(state, p, params);
    score -= setup_synergy_params(state, 1 - p, params);
    score
}

fn setup_synergy_params(state: &ColonistState, p: usize, params: &LeafParams) -> f32 {
    let prod = state.effective_production(p, true);
    let ports = state.player_ports_mask(p);
    let port_relief = if (ports & (1u8 << 5)) != 0 { 0.65 } else { 1.0 };
    let mut syn = 0.0f32;
    if prod[WHEAT] <= 0.0 {
        syn -= params.open_missing_wheat * port_relief;
    }
    if prod[ORE] <= 0.0 {
        syn -= params.open_missing_ore * port_relief;
    }
    if prod[WOOD] <= 0.0 || prod[BRICK] <= 0.0 {
        syn -= 0.9 * port_relief;
    }
    let mut num_mask = 0u16;
    let mut s = state.settlements[p];
    while s != 0 {
        let nid = s.trailing_zeros() as usize;
        s &= s - 1;
        let tc = NODE_TILE_COUNT[nid] as usize;
        for i in 0..tc {
            let tid = NODE_TILES[nid][i] as usize;
            let num = state.tile_number[tid];
            if num >= 2 && num <= 12 {
                num_mask |= 1u16 << num;
            }
        }
    }
    syn += params.open_num_div * (num_mask.count_ones() as f32);
    syn
}

fn opening_minimax_params(
    state: &ColonistState,
    root_p: usize,
    mut alpha: f32,
    mut beta: f32,
    params: &LeafParams,
) -> f32 {
    if !state.is_initial_build || state.winner != NO_IDX {
        return opening_completion_value_params(state, root_p, params);
    }
    let acting = state.current_player as usize;
    let maximizing = acting == root_p;
    let mut actions = Vec::with_capacity(54);
    generate_actions(state, &mut actions);
    if actions.is_empty() {
        return opening_completion_value_params(state, root_p, params);
    }

    let mut dummy_rng = FastRng::new(1);
    if state.prompt == Prompt::BuildInitialRoad {
        let nxt = best_initial_road_state(state, acting);
        return opening_minimax_params(&nxt, root_p, alpha, beta, params);
    }

    let total_setts = (state.settlements[0].count_ones() + state.settlements[1].count_ones()) as usize;
    let k_limit = match 4usize.saturating_sub(total_setts) {
        4 => 6,
        3 => 6,
        2 => 7,
        _ => 10,
    };

    let mut scored: Vec<(f32, Action)> = actions
        .into_iter()
        .map(|a| {
            let nid = match a {
                Action::BuildSettlement(n) => n as usize,
                _ => 0,
            };
            (static_setup_score(state, acting, nid), a)
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    scored.truncate(k_limit);

    if maximizing {
        let mut best = f32::NEG_INFINITY;
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let after_road = best_initial_road_state(&nxt, acting);
            let val = opening_minimax_params(&after_road, root_p, alpha, beta, params);
            if val > best {
                best = val;
            }
            if best > alpha {
                alpha = best;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    } else {
        let mut best = f32::INFINITY;
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let after_road = best_initial_road_state(&nxt, acting);
            let val = opening_minimax_params(&after_road, root_p, alpha, beta, params);
            if val < best {
                best = val;
            }
            if best < beta {
                beta = best;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    }
}

/// Parameterized same-turn beam planner (exact P V2 when `params == LeafParams::default()`).
pub fn choose_planner_action_params(
    state: &ColonistState,
    beam_width: usize,
    max_depth: usize,
    params: &LeafParams,
) -> Action {
    let mut actions = Vec::with_capacity(64);
    generate_actions(state, &mut actions);
    if actions.len() <= 1 {
        return actions.first().copied().unwrap_or(Action::EndTurn);
    }

    let p = state.current_player as usize;

    // 1. Opening phase.
    if state.is_initial_build {
        if state.prompt == Prompt::BuildInitialRoad {
            let mut best_a = actions[0];
            let mut best_v = f32::NEG_INFINITY;
            let mut alpha = f32::NEG_INFINITY;
            let mut dummy = FastRng::new(1);
            for &a in &actions {
                let mut child = *state;
                apply_action(&mut child, a, &mut dummy);
                let v = opening_minimax_params(&child, p, alpha, f32::INFINITY, params);
                if v > best_v {
                    best_v = v;
                    best_a = a;
                }
                if best_v > alpha {
                    alpha = best_v;
                }
            }
            return best_a;
        }
        let total_setts =
            (state.settlements[0].count_ones() + state.settlements[1].count_ones()) as usize;
        let k_limit = match 4usize.saturating_sub(total_setts) {
            4 => 6,
            3 => 6,
            2 => 7,
            _ => 10,
        };
        let mut scored: Vec<(f32, Action)> = actions
            .iter()
            .map(|&a| {
                let nid = match a {
                    Action::BuildSettlement(n) => n as usize,
                    _ => 0,
                };
                (static_setup_score(state, p, nid), a)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        scored.truncate(k_limit);

        let mut best_a = scored[0].1;
        let mut best_v = f32::NEG_INFINITY;
        let mut alpha = f32::NEG_INFINITY;
        let mut dummy_rng = FastRng::new(1);
        for (_, a) in scored {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy_rng);
            let after_road = best_initial_road_state(&nxt, p);
            let v = opening_minimax_params(&after_road, p, alpha, f32::INFINITY, params);
            if v > best_v {
                best_v = v;
                best_a = a;
            }
            if best_v > alpha {
                alpha = best_v;
            }
        }
        return best_a;
    }

    // 2. Discard prompt.
    if state.prompt == Prompt::Discard {
        let k = state.discard_counts[p];
        if k <= 1 {
            let mut best_a = actions[0];
            let mut best_v = f32::NEG_INFINITY;
            let mut rng = FastRng::new(1);
            for &a in &actions {
                let mut nxt = *state;
                apply_action(&mut nxt, a, &mut rng);
                let v = leaf_value_params(&nxt, p, false, None, params);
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
                        let v = leaf_value_params(&sim, p, false, None, params);
                        if v > best_v {
                            best_v = v;
                            best_drop = [d0, d1, d2, d3, d4];
                        }
                    }
                }
            }
        }
        for &a in &actions {
            if let Action::Discard(r) = a {
                if best_drop[r as usize] > 0 {
                    return a;
                }
            }
        }
        return actions[0];
    }

    // 3. Move robber prompt.
    if state.prompt == Prompt::MoveRobber {
        let opp = 1 - p;
        let mut best_a = actions[0];
        let mut best_v = f32::NEG_INFINITY;
        for &a in &actions {
            if let Action::MoveRobber(tid, victim) = a {
                let mut sim = *state;
                sim.robber_tile = tid;
                sim.prompt = Prompt::PlayTurn;
                let mut s = leaf_value_params(&sim, p, false, None, params);
                if victim != NO_IDX && state.hand_total(opp) > 0 {
                    s += 1.45;
                }
                if s > best_v {
                    best_v = s;
                    best_a = a;
                }
            }
        }
        return best_a;
    }

    // 4. Mid-RoadBuilding free road choice.
    if state.is_road_building {
        let mut best_a = actions[0];
        let mut best_v = f32::NEG_INFINITY;
        let mut dummy = FastRng::new(1);
        for &a in &actions {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut dummy);
            let v = leaf_value_params(&nxt, p, false, None, params);
            if v > best_v {
                best_v = v;
                best_a = a;
            }
        }
        return best_a;
    }

    // 5. Pre-roll PLAY_TURN: Roll vs Knight.
    if !state.has_rolled[p] {
        let baseline = leaf_value_params(state, p, false, None, params);
        if actions.contains(&Action::PlayKnight) {
            let mut sim = *state;
            let mut dummy = FastRng::new(1);
            apply_action(&mut sim, Action::PlayKnight, &mut dummy);
            if sim.winner as usize == p || sim.actual_vp[p] >= sim.vps_to_win {
                return Action::PlayKnight;
            }
            let mut r_acts = Vec::with_capacity(20);
            generate_actions(&sim, &mut r_acts);
            let mut best_k = f32::NEG_INFINITY;
            for &ra in &r_acts {
                if let Action::MoveRobber(tid, victim) = ra {
                    let mut after = sim;
                    after.robber_tile = tid;
                    after.prompt = Prompt::PlayTurn;
                    let mut v = leaf_value_params(&after, p, false, None, params);
                    if victim != NO_IDX {
                        v += 1.35;
                    }
                    if tile_has_player_building(state, state.robber_tile as usize, p) {
                        v += 8.0 * number_probability(state.tile_number[state.robber_tile as usize]);
                    }
                    if v > best_k {
                        best_k = v;
                    }
                }
            }
            if best_k > baseline {
                return Action::PlayKnight;
            }
        }
        return Action::Roll;
    }

    // 6. Post-roll PLAY_TURN: same-turn beam search with `params`!
    let opp = 1 - p;
    let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
    let mut dummy_rng = FastRng::new(1);

    let mut end_st = *state;
    apply_action(&mut end_st, Action::EndTurn, &mut dummy_rng);
    let base_end_v = leaf_value_params(&end_st, p, true, cached_p7, params);
    let mut best_first = Action::EndTurn;
    let mut best_score = base_end_v;

    let eval_buy_dev_p = |st: &ColonistState| -> f32 {
        let unseen = public_unseen_dev_counts(st, p);
        let total: f32 = unseen.iter().map(|&c| c as f32).sum();
        if total <= 0.0 {
            return f32::NEG_INFINITY;
        }
        let mut base = *st;
        base.hands[p][SHEEP] -= 1;
        base.hands[p][WHEAT] -= 1;
        base.hands[p][ORE] -= 1;
        base.bank[SHEEP] += 1;
        base.bank[WHEAT] += 1;
        base.bank[ORE] += 1;
        let mut ev = 0.0f32;
        for d in 0..5 {
            if unseen[d] == 0 {
                continue;
            }
            let prob = (unseen[d] as f32) / total;
            let val = if d == DEV_VP && base.actual_vp[p] + 1 >= base.vps_to_win {
                CHANCE_WIN_UTILITY
            } else {
                let mut s = base;
                s.devs_in_hand[p][d] += 1;
                if d == DEV_VP {
                    s.actual_vp[p] += 1;
                }
                leaf_value_params(&s, p, true, cached_p7, params)
            };
            ev += prob * val;
        }
        ev
    };

    for &a in &actions {
        match a {
            Action::BuyDevCard => {
                let v = eval_buy_dev_p(state);
                if v > best_score {
                    best_score = v;
                    best_first = a;
                }
            }
            Action::PlayKnight => {
                let mut sim = *state;
                apply_action(&mut sim, a, &mut dummy_rng);
                if sim.winner as usize == p || sim.actual_vp[p] >= sim.vps_to_win {
                    return a;
                }
                let mut r_acts = Vec::with_capacity(20);
                generate_actions(&sim, &mut r_acts);
                for &ra in &r_acts {
                    if let Action::MoveRobber(tid, victim) = ra {
                        let mut after = sim;
                        after.robber_tile = tid;
                        after.prompt = Prompt::PlayTurn;
                        let mut v = leaf_value_params(&after, p, true, cached_p7, params);
                        if victim != NO_IDX {
                            v += 1.35;
                        }
                        if v > best_score {
                            best_score = v;
                            best_first = a;
                        }
                    }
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
                    let mut opp_rem = gain;
                    for r in 0..5 {
                        let take = sim.hands[opp][r].min(opp_rem);
                        sim.hands[opp][r] -= take;
                        opp_rem -= take;
                    }
                    let v = leaf_value_params(&sim, p, true, cached_p7, params) + 0.55 * exp_steal;
                    if v > best_score {
                        best_score = v;
                        best_first = a;
                    }
                }
            }
            _ => {}
        }
    }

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
                    return ra;
                }
                let tkey = turn_transposition_key(&nxt, p);
                if !visited.insert(tkey) {
                    continue;
                }
                if !nxt.is_road_building {
                    let mut after_end = nxt;
                    apply_action(&mut after_end, Action::EndTurn, &mut dummy_rng);
                    let end_v = leaf_value_params(&after_end, p, true, cached_p7, params);
                    if end_v > best_score {
                        best_score = end_v;
                        best_first = ra;
                    }
                    // Immediately evaluate BuyDevCard on `nxt` (matches Python lines 1831-1849!).
                    if nxt.dev_deck_len > 0
                        && nxt.hands[p][SHEEP] >= 1
                        && nxt.hands[p][WHEAT] >= 1
                        && nxt.hands[p][ORE] >= 1
                    {
                        let bv = eval_buy_dev_p(&nxt);
                        if bv > best_score {
                            best_score = bv;
                            best_first = ra;
                        }
                    }
                    let rank_v = if nxt.hand_total(p) <= nxt.discard_limit {
                        end_v
                    } else {
                        leaf_value_params(&nxt, p, false, cached_p7, params)
                    };
                    next_frontier.push((rank_v, Some(ra), nxt, new_sold));
                } else {
                    let rank_v = leaf_value_params(&nxt, p, false, cached_p7, params) + 4.0;
                    next_frontier.push((rank_v, Some(ra), nxt, new_sold));
                }
            }
        }
        next_frontier.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        next_frontier.truncate(beam_width);
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    best_first
}

/// Play one mirrored pair of `cand_params` vs `opp_params` on the exact same board/dice!
pub fn play_params_vs_params_pair(
    seed: u64,
    cand_params: &LeafParams,
    opp_params: &LeafParams,
    beam_width: usize,
    max_depth: usize,
) -> (u8, u8, i32, i32) {
    let play_one = |cand_seat: usize| -> (u8, i32) {
        let mut st = ColonistState::new(seed);
        let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(1));
        let mut ticks = 0u32;
        while st.winner == NO_IDX && ticks < 2500 {
            let par = if st.current_player as usize == cand_seat {
                cand_params
            } else {
                opp_params
            };
            let a = choose_planner_action_params(&st, beam_width, max_depth, par);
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

/// Play one mirrored pair with SEPARATE opening and midgame `LeafParams`!
pub fn play_split_params_pair(
    seed: u64,
    cand_open: &LeafParams,
    cand_mid: &LeafParams,
    opp_open: &LeafParams,
    opp_mid: &LeafParams,
    beam_width: usize,
    max_depth: usize,
) -> (u8, u8, i32, i32) {
    let play_one = |cand_seat: usize| -> (u8, i32) {
        let mut st = ColonistState::new(seed);
        let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(1));
        let mut ticks = 0u32;
        while st.winner == NO_IDX && ticks < 2500 {
            let par = if st.current_player as usize == cand_seat {
                if st.is_initial_build { cand_open } else { cand_mid }
            } else {
                if st.is_initial_build { opp_open } else { opp_mid }
            };
            let a = choose_planner_action_params(&st, beam_width, max_depth, par);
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

/// Play one mirrored pair of Exact 11-Dice 2-Ply Expectimax vs Rust `P`.
pub fn play_expectimax_vs_p_pair(
    seed: u64,
    top_k: usize,
    close_margin: f32,
    opp_beam: usize,
    opp_depth: usize,
    blend_expectimax: f32,
) -> (u8, u8, i32, i32) {
    let play_one = |cand_seat: usize| -> (u8, i32) {
        let mut st = ColonistState::new(seed);
        let mut rng = FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(1));
        let mut ticks = 0u32;
        while st.winner == NO_IDX && ticks < 2500 {
            let a = if st.current_player as usize == cand_seat {
                choose_expectimax_action(&st, top_k, close_margin, opp_beam, opp_depth, blend_expectimax)
            } else {
                choose_planner_action(&st, 10, 4)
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
