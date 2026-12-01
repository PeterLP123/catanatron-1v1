//! High-speed hidden-info-safe Rust Colonist 1v1 planner, opening minimax, and belief rollouts.

use crate::actions::{apply_action, generate_actions};
use crate::dice::FastRng;
use crate::state::{
    tile_has_player_building, Action, ColonistState, Prompt, BRICK, DEV_KNIGHT, DEV_MONOPOLY,
    DEV_ROAD_BUILDING, DEV_VP, DEV_YOP, ORE, PORT_3TO1, SHEEP, WHEAT, WOOD,
};
use crate::topology::{
    number_probability, EDGES, NODE_DEGREE, NODE_NEIGHBORS, NODE_TILES, NODE_TILE_COUNT, NO_IDX,
};

pub const TERMINAL_WIN_SCORE: f32 = 1_000_000.0;
const CHANCE_WIN_UTILITY: f32 = 220.0;
const RES_WEIGHTS: [f32; 5] = [1.00, 1.00, 0.90, 1.15, 1.12];

/// Strictly hidden-info-safe Colonist 1v1 leaf evaluator (never reads opponent hidden state).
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
    if state.actual_vp[p] >= state.vps_to_win {
        return TERMINAL_WIN_SCORE;
    }

    let opp = 1 - p;
    let my_vp = state.actual_vp[p] as f32;
    let opp_vis_vp = state.visible_vp[opp] as f32;
    let opp_devs = state.dev_in_hand_total(opp) as f32;

    // Estimate opponent hidden VP strictly from public unseen dev pool.
    let opp_est_hidden_vp = if opp_devs > 0.0 {
        let unseen = public_unseen_dev_counts(state, p);
        let unseen_tot: f32 = unseen.iter().map(|&c| c as f32).sum();
        if unseen_tot > 0.0 {
            (opp_devs * (unseen[DEV_VP] as f32) / unseen_tot).min(opp_devs)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let opp_est_vp = opp_vis_vp + opp_est_hidden_vp;

    let max_vp = my_vp.max(opp_vis_vp);
    let endgame_mult = 1.0 + 1.5 * ((max_vp - 6.0).max(0.0) / 9.0);
    let mut score = (10.0 * endgame_mult) * (my_vp - opp_est_vp);

    // Production value with gentle late-game decay.
    let prod_decay = (1.0 - 0.08 * (max_vp - 8.0).max(0.0)).max(0.35);
    let my_prod = state.effective_production(p, true);
    let opp_prod = state.effective_production(opp, true);

    let mut my_wprod = 0.0f32;
    let mut opp_wprod = 0.0f32;
    let mut my_covered = 0i32;
    let mut opp_covered = 0i32;
    for r in 0..5 {
        my_wprod += my_prod[r] * RES_WEIGHTS[r];
        opp_wprod += opp_prod[r] * RES_WEIGHTS[r];
        if my_prod[r] > 0.0 {
            my_covered += 1;
        }
        if opp_prod[r] > 0.0 {
            opp_covered += 1;
        }
    }
    score += 32.0 * prod_decay * (my_wprod - opp_wprod);
    score += 1.4 * prod_decay * ((my_covered - opp_covered) as f32);

    // Port synergies.
    score += prod_decay * (port_value(state, p, &my_prod) - port_value(state, opp, &opp_prod));

    // Expansion potential (buildable spots on own road network).
    if state.setts_left[p] > 0 {
        let mut open_m = state.reachable_nodes_mask(p) & state.board_buildable;
        let mut best_q = 0.0f32;
        let mut count = 0u32;
        while open_m != 0 {
            let nid = open_m.trailing_zeros() as usize;
            open_m &= open_m - 1;
            count += 1;
            let q = node_quality(state, nid, &my_prod, state.player_ports_mask(p));
            if q > best_q {
                best_q = q;
            }
        }
        score += prod_decay * (7.5 * best_q + 0.45 * (count.min(4) as f32));
    }

    // Largest Army & Longest Road race progress.
    let my_knights = state.devs_played[p][DEV_KNIGHT] as f32;
    let opp_knights = state.devs_played[opp][DEV_KNIGHT] as f32;
    if state.largest_army_holder as usize != p {
        let target = if state.largest_army_holder == NO_IDX {
            3.0
        } else {
            (state.largest_army_len as f32) + 1.0
        };
        let gap = (target - my_knights).max(0.0);
        if gap <= 2.0 {
            score += (3.0 - gap) * 1.4;
        }
    }
    score += 0.9 * (my_knights - opp_knights);

    let my_rl = state.road_len[p] as f32;
    let opp_rl = state.road_len[opp] as f32;
    score += 0.55 * (my_rl.min(7.0) - opp_rl.min(7.0));
    if state.longest_road_holder as usize != p && my_rl >= 3.0 {
        let target = if state.longest_road_holder == NO_IDX {
            5.0
        } else {
            (state.longest_road_len as f32) + 1.0
        };
        let gap = (target - my_rl).max(0.0);
        if gap <= 2.0 {
            score += (3.0 - gap) * 1.1;
        }
    }

    // Own private dev cards in hand.
    score += 1.9 * (state.devs_in_hand[p][DEV_KNIGHT] as f32);
    score += 2.6 * (state.devs_in_hand[p][DEV_YOP] as f32);
    score += 3.0 * (state.devs_in_hand[p][DEV_MONOPOLY] as f32);
    score += 2.3 * (state.devs_in_hand[p][DEV_ROAD_BUILDING] as f32);
    // Opponent unplayed non-VP dev threat (strictly from public count).
    score -= 1.3 * (opp_devs - opp_est_hidden_vp).max(0.0);

    // Own hand value + construction synergy + Colonist 9-card discard risk.
    let h = &state.hands[p];
    let num_own = state.hand_total(p);
    let safe_cards = num_own.min(state.discard_limit) as f32;
    let hand_w = (h[WOOD] as f32) * 0.55
        + (h[BRICK] as f32) * 0.55
        + (h[SHEEP] as f32) * 0.50
        + (h[WHEAT] as f32) * 0.68
        + (h[ORE] as f32) * 0.68;
    score += hand_w.min(safe_cards * 0.65);

    // Near-build readiness bonuses.
    if state.cities_left[p] > 0 && state.settlements[p] != 0 {
        let city_have = h[WHEAT].min(2) + h[ORE].min(3);
        if city_have >= 4 {
            score += 1.35 * ((city_have - 3) as f32);
        }
    }
    if state.setts_left[p] > 0 && (state.reachable_nodes_mask(p) & state.board_buildable) != 0 {
        let sett_have = h[WOOD].min(1) + h[BRICK].min(1) + h[SHEEP].min(1) + h[WHEAT].min(1);
        if sett_have >= 3 {
            score += 0.9 * ((sett_have - 2) as f32);
        }
    }
    if is_end_of_turn && num_own > state.discard_limit {
        let p7 = cached_p7.unwrap_or_else(|| state.dice.seven_probability(opp) as f32);
        let lost = (num_own / 2) as f32;
        score -= 1.65 * lost * (p7 / (1.0 / 6.0));
    }

    // Public opponent hand count penalty.
    let opp_cards = state.hand_total(opp).min(state.discard_limit) as f32;
    score -= 0.45 * opp_cards;

    score
}

#[inline]
fn port_value(state: &ColonistState, p: usize, prod: &[f32; 5]) -> f32 {
    let ports = state.player_ports_mask(p);
    let mut v = 0.0f32;
    let tot: f32 = prod.iter().sum();
    if (ports & (1u8 << 5)) != 0 {
        v += 1.5 + 4.5 * tot;
    }
    for r in 0..5 {
        if (ports & (1u8 << r)) != 0 {
            v += 0.7 + 16.0 * prod[r];
        }
    }
    v
}

#[inline]
fn node_quality(state: &ColonistState, nid: usize, existing_prod: &[f32; 5], ports: u8) -> f32 {
    let tc = NODE_TILE_COUNT[nid] as usize;
    let mut q = 0.0f32;
    for i in 0..tc {
        let tid = NODE_TILES[nid][i] as usize;
        let res = state.tile_resource[tid];
        if res < 5 {
            let r = res as usize;
            let prob = number_probability(state.tile_number[tid]);
            let scarcity = if existing_prod[r] <= 0.0 { 1.45 } else { 1.0 };
            q += prob * RES_WEIGHTS[r] * scarcity;
        }
    }
    let pr = state.node_port[nid];
    if pr != NO_IDX && (ports & (1u8 << pr)) == 0 {
        if pr == PORT_3TO1 {
            q += 0.09;
        } else {
            q += 0.04 + 0.55 * existing_prod[pr as usize];
        }
    }
    q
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

/// Opening completion value (matches Python `_opening_completion_value`).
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
    // Unique roll numbers across settlements.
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

fn static_setup_score(state: &ColonistState, p: usize, nid: usize) -> f32 {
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

fn best_initial_road_state(after_sett: &ColonistState, p: usize) -> ColonistState {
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

/// Optimal global multi-card 7-discard (chooses the exact resource to drop next so the
/// final kept hand maximizes `leaf_value`).
fn best_discard_action(state: &ColonistState, p: usize, actions: &[Action]) -> Action {
    let k = state.discard_counts[p];
    if k <= 1 {
        let mut best_a = actions[0];
        let mut best_v = f32::NEG_INFINITY;
        let mut rng = FastRng::new(1);
        for &a in actions {
            let mut nxt = *state;
            apply_action(&mut nxt, a, &mut rng);
            let v = leaf_value(&nxt, p, true, None);
            if v > best_v {
                best_v = v;
                best_a = a;
            }
        }
        return best_a;
    }

    // Enumerate all valid discard vectors d[0..5] with sum(d) == k and d[r] <= hand[r].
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
                    let v = leaf_value(&sim, p, true, None);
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

/// Strictly hidden-info-safe robber placement score.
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
    for &nid in crate::topology::TILE_NODES[tid].iter() {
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

    let mut s = 34.0 * opp_blocked - 40.0 * own_blocked;
    if victim != NO_IDX {
        // Stealing 1 card from opponent: +1.15 baseline value (weighted slightly by public belief).
        s += 1.35;
    }
    s
}

/// Strictly hidden-info-safe same-turn beam planner (Rust port of `ColonistPlannerPlayer`).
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

    // 1. Opening phase: 4-ply snake-draft alpha-beta minimax.
    if state.is_initial_build {
        if state.prompt == Prompt::BuildInitialRoad {
            let after = best_initial_road_state(state, p);
            let added = after.roads[p] ^ state.roads[p];
            if added != 0 {
                return Action::BuildRoad(added.trailing_zeros() as u8);
            }
            return actions[0];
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

    // 2. Discard prompt: exact global multi-card subset optimization.
    if state.prompt == Prompt::Discard {
        return best_discard_action(state, p, &actions);
    }

    // 3. Move robber prompt: strictly public robber heuristic.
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

    // 4. Pre-roll PLAY_TURN: check whether playing a Knight before rolling beats rolling.
    if !state.has_rolled[p] {
        // Play Knight pre-roll if robber is currently on our high-pip tile or gives Largest Army.
        let mut knight_bonus = 0.0f32;
        if actions.contains(&Action::PlayKnight) {
            let r_tid = state.robber_tile as usize;
            if tile_has_player_building(state, r_tid, p) {
                knight_bonus += 2.0;
            }
            let my_k = state.devs_played[p][DEV_KNIGHT];
            if state.largest_army_holder as usize != p
                && ((state.largest_army_holder == NO_IDX && my_k == 2)
                    || (state.largest_army_holder != NO_IDX && my_k == state.largest_army_len))
            {
                knight_bonus += 3.0;
            }
            if knight_bonus > 0.5 && state.actual_vp[p] + 2 >= state.vps_to_win {
                return Action::PlayKnight;
            }
            if knight_bonus >= 2.0 {
                return Action::PlayKnight;
            }
        }
        return Action::Roll;
    }

    // 5. Post-roll PLAY_TURN: same-turn beam search!
    let opp = 1 - p;
    let cached_p7 = Some(state.dice.seven_probability(opp) as f32);
    let mut best_first = Action::EndTurn;
    let mut best_score = leaf_value(state, p, true, cached_p7);
    let mut dummy_rng = FastRng::new(1);

    // Evaluate non-deterministic / special root actions (BuyDevCard, Knight, Monopoly).
    for &a in &actions {
        match a {
            Action::BuyDevCard => {
                let v = eval_buy_dev_ev(state, p, cached_p7);
                if v > best_score {
                    best_score = v;
                    best_first = a;
                }
            }
            Action::PlayKnight => {
                let mut sim = *state;
                apply_action(&mut sim, a, &mut dummy_rng);
                let mut r_acts = Vec::with_capacity(20);
                generate_actions(&sim, &mut r_acts);
                let best_rob = r_acts
                    .iter()
                    .copied()
                    .max_by(|&x, &y| {
                        robber_action_score(&sim, p, x)
                            .partial_cmp(&robber_action_score(&sim, p, y))
                            .unwrap()
                    });
                if let Some(ra) = best_rob {
                    // Score strictly using public robber gain (no peeking at victim hand!).
                    let rob_gain = robber_action_score(&sim, p, ra);
                    sim.robber_tile = match ra {
                        Action::MoveRobber(t, _) => t,
                        _ => sim.robber_tile,
                    };
                    sim.prompt = Prompt::PlayTurn;
                    let v = leaf_value(&sim, p, true, cached_p7) + 0.15 * rob_gain.max(0.0);
                    if v > best_score {
                        best_score = v;
                        best_first = a;
                    }
                }
            }
            Action::PlayMonopoly(res) => {
                // Strictly public expected steal count from `state.belief.expected[opp][res]`!
                let exp_steal = state.belief.expected[opp][res as usize];
                if exp_steal >= 1.5 {
                    let mut sim = *state;
                    sim.devs_in_hand[p][DEV_MONOPOLY] -= 1;
                    sim.has_played_dev[p] = true;
                    sim.devs_played[p][DEV_MONOPOLY] += 1;
                    let gain = exp_steal.round() as u8;
                    sim.hands[p][res as usize] = sim.hands[p][res as usize].saturating_add(gain);
                    let v = leaf_value(&sim, p, true, cached_p7) + 0.65 * exp_steal;
                    if v > best_score {
                        best_score = v;
                        best_first = a;
                    }
                }
            }
            _ => {}
        }
    }

    // Beam search over deterministic post-roll actions (build, trade, YoP, Road Building).
    // Each beam item: `(rank_score, first_action, state)`.
    let mut frontier: Vec<(f32, Action, ColonistState)> = Vec::with_capacity(beam_width * 4);
    let mut next_frontier: Vec<(f32, Action, ColonistState)> = Vec::with_capacity(beam_width * 8);
    let mut sub_actions = Vec::with_capacity(64);

    // Depth 1 expansion
    for &a in &actions {
        if !is_deterministic_beam_action(a) {
            continue;
        }
        let mut nxt = *state;
        apply_action(&mut nxt, a, &mut dummy_rng);
        if nxt.winner as usize == p || nxt.actual_vp[p] >= nxt.vps_to_win {
            return a;
        }
        let end_v = leaf_value(&nxt, p, true, cached_p7);
        if end_v > best_score {
            best_score = end_v;
            best_first = a;
        }
        let rank_v = if nxt.hand_total(p) <= nxt.discard_limit {
            end_v
        } else {
            leaf_value(&nxt, p, false, cached_p7)
        };
        frontier.push((rank_v, a, nxt));
    }

    frontier.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    frontier.truncate(beam_width);

    for _depth in 2..=max_depth {
        if frontier.is_empty() {
            break;
        }
        next_frontier.clear();
        for &(_, first_a, ref st) in &frontier {
            generate_actions(st, &mut sub_actions);
            for &a in &sub_actions {
                if a == Action::BuyDevCard {
                    let v = eval_buy_dev_ev(st, p, cached_p7);
                    if v > best_score {
                        best_score = v;
                        best_first = first_a;
                    }
                    continue;
                }
                if !is_deterministic_beam_action(a) {
                    continue;
                }
                let mut nxt = *st;
                apply_action(&mut nxt, a, &mut dummy_rng);
                if nxt.winner as usize == p || nxt.actual_vp[p] >= nxt.vps_to_win {
                    return first_a;
                }
                let end_v = leaf_value(&nxt, p, true, cached_p7);
                if end_v > best_score {
                    best_score = end_v;
                    best_first = first_a;
                }
                let rank_v = if nxt.hand_total(p) <= nxt.discard_limit {
                    end_v
                } else {
                    leaf_value(&nxt, p, false, cached_p7)
                };
                next_frontier.push((rank_v, first_a, nxt));
            }
        }
        next_frontier.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        next_frontier.truncate(beam_width);
        std::mem::swap(&mut frontier, &mut next_frontier);
    }

    best_first
}

#[inline]
fn is_deterministic_beam_action(a: Action) -> bool {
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

/// Zero-copy public-unseen expected value of buying a dev card.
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

    let base_v = leaf_value(&base, p, true, cached_p7);
    let mut ev = 0.0f32;
    let max_vp = (base.actual_vp[p].max(base.visible_vp[1 - p])) as f32;
    let vp_val = 10.0 * (1.0 + 1.5 * ((max_vp - 6.0).max(0.0) / 9.0));
    let card_deltas = [1.9f32, 2.6, 3.0, 2.3, vp_val];

    for d in 0..5 {
        if unseen[d] == 0 {
            continue;
        }
        let prob = (unseen[d] as f32) / total;
        let val = if d == DEV_VP && base.actual_vp[p] + 1 >= base.vps_to_win {
            CHANCE_WIN_UTILITY
        } else {
            base_v + card_deltas[d]
        };
        ev += prob * val;
    }
    ev
}

/// Ultra-fast 1-ply greedy policy for multi-turn rollouts (~3 microseconds/decision).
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

    // Fast 1-ply value-greedy post-roll move.
    let mut best_a = Action::EndTurn;
    let mut best_v = leaf_value(state, p, true, None);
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
            leaf_value(&nxt, p, true, None)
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
/// Returns `(winner, vp0, vp1, num_turns)`.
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

/// Strictly hidden-info-safe belief-sampled multi-turn rollout evaluation from `state`
/// for `viewer` (`0` or `1`). Determinizes opponent hidden state fresh per rollout!
/// Returns `(win_score_mean, leaf_or_vp_mean)` where terminal wins score `1.0`/`0.0`
/// and non-terminal cutoffs use sigmoid(leaf_value / 25.0).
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
        // Strictly hidden-info-safe determinization from public belief!
        let mut sim = state.determinize_for_viewer(viewer, &mut rng);
        let mut steps = 0u32;
        while sim.winner == NO_IDX && sim.num_turns < target_turn && steps < 400 {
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
                score_sum += 15.0;
            } else {
                score_sum -= 15.0;
            }
        } else {
            let lv = leaf_value(&sim, viewer, true, None) as f64;
            let p_win = 1.0 / (1.0 + (-lv / 22.0).exp());
            win_sum += p_win;
            score_sum += lv;
        }
    }

    let n = num_rollouts.max(1) as f64;
    ((win_sum / n) as f32, (score_sum / n) as f32)
}
