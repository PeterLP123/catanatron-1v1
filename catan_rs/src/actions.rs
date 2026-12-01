//! Exact Colonist 1v1 legal action generator and state transition engine.

use crate::dice::FastRng;
use crate::state::{
    clear_proximity, tile_has_player_building, Action, ColonistState, Prompt, BRICK, DEV_KNIGHT,
    DEV_MONOPOLY, DEV_ROAD_BUILDING, DEV_VP, DEV_YOP, FRIENDLY_ROBBER_VP, ORE, SHEEP, WHEAT, WOOD,
};
use crate::topology::{
    EDGES, NODE_DEGREE, NODE_EDGES, NODE_TILES, NODE_TILE_COUNT, NO_IDX, NUM_EDGES, NUM_TILES,
    TILE_NODES,
};

/// Generate all legal Colonist 1v1 actions for `state.current_player` into `out`.
pub fn generate_actions(state: &ColonistState, out: &mut Vec<Action>) {
    out.clear();
    if state.winner != NO_IDX {
        return;
    }
    let p = state.current_player as usize;

    match state.prompt {
        Prompt::BuildInitialSettlement => {
            let mut m = state.board_buildable;
            while m != 0 {
                let nid = m.trailing_zeros() as u8;
                m &= m - 1;
                out.push(Action::BuildSettlement(nid));
            }
        }
        Prompt::BuildInitialRoad => {
            let last_node = state.last_initial_settlement[p] as usize;
            let deg = NODE_DEGREE[last_node] as usize;
            let occupied = state.roads[0] | state.roads[1];
            for i in 0..deg {
                let eid = NODE_EDGES[last_node][i];
                if (occupied & (1u128 << eid)) == 0 {
                    out.push(Action::BuildRoad(eid));
                }
            }
        }
        Prompt::Discard => {
            if state.discard_counts[p] > 0 {
                for r in 0..5 {
                    if state.hands[p][r] > 0 {
                        out.push(Action::Discard(r as u8));
                    }
                }
            }
        }
        Prompt::MoveRobber => {
            generate_robber_actions(state, p, out);
        }
        Prompt::PlayTurn => {
            if state.is_road_building {
                generate_road_actions(state, p, false, out);
                return;
            }
            // Dev cards playable both before and after rolling (max 1 non-VP per turn, owned at start).
            if !state.has_played_dev[p] {
                if state.devs_in_hand[p][DEV_YOP] > 0 && state.devs_owned_at_start[p][DEV_YOP] {
                    generate_yop_actions(state, out);
                }
                if state.devs_in_hand[p][DEV_MONOPOLY] > 0
                    && state.devs_owned_at_start[p][DEV_MONOPOLY]
                {
                    for r in 0..5u8 {
                        out.push(Action::PlayMonopoly(r));
                    }
                }
                if state.devs_in_hand[p][DEV_KNIGHT] > 0
                    && state.devs_owned_at_start[p][DEV_KNIGHT]
                {
                    out.push(Action::PlayKnight);
                }
                if state.devs_in_hand[p][DEV_ROAD_BUILDING] > 0
                    && state.devs_owned_at_start[p][DEV_ROAD_BUILDING]
                    && has_any_buildable_road(state, p)
                {
                    out.push(Action::PlayRoadBuilding);
                }
            }

            if !state.has_rolled[p] {
                out.push(Action::Roll);
            } else {
                out.push(Action::EndTurn);
                generate_road_actions(state, p, true, out);
                generate_settlement_actions(state, p, out);
                generate_city_actions(state, p, out);

                // Buy dev card
                if state.dev_deck_len > 0
                    && state.hands[p][SHEEP] >= 1
                    && state.hands[p][WHEAT] >= 1
                    && state.hands[p][ORE] >= 1
                {
                    out.push(Action::BuyDevCard);
                }

                // Maritime trades
                generate_maritime_trade_actions(state, p, out);
            }
        }
    }
}

fn generate_yop_actions(state: &ColonistState, out: &mut Vec<Action>) {
    // Match exact Python year_of_plenty_possibilities (including 1-card bank scarcity).
    let mut single_added = [false; 5];
    for r1 in 0..5 {
        for r2 in r1..5 {
            if r1 == r2 {
                if state.bank[r1] >= 2 {
                    out.push(Action::PlayYearOfPlenty(r1 as u8, r2 as u8));
                } else if state.bank[r1] >= 1 && !single_added[r1] {
                    single_added[r1] = true;
                    out.push(Action::PlayYearOfPlenty(r1 as u8, NO_IDX));
                }
            } else if state.bank[r1] >= 1 && state.bank[r2] >= 1 {
                out.push(Action::PlayYearOfPlenty(r1 as u8, r2 as u8));
            } else {
                if state.bank[r1] >= 1 && !single_added[r1] {
                    single_added[r1] = true;
                    out.push(Action::PlayYearOfPlenty(r1 as u8, NO_IDX));
                }
                if state.bank[r2] >= 1 && !single_added[r2] {
                    single_added[r2] = true;
                    out.push(Action::PlayYearOfPlenty(r2 as u8, NO_IDX));
                }
            }
        }
    }
}

#[inline]
fn has_any_buildable_road(state: &ColonistState, p: usize) -> bool {
    if state.roads_left[p] == 0 {
        return false;
    }
    let exp = state.road_expandable_nodes(p);
    let occupied = state.roads[0] | state.roads[1];
    let mut m = exp;
    while m != 0 {
        let nid = m.trailing_zeros() as usize;
        m &= m - 1;
        let deg = NODE_DEGREE[nid] as usize;
        for i in 0..deg {
            let eid = NODE_EDGES[nid][i];
            if (occupied & (1u128 << eid)) == 0 {
                return true;
            }
        }
    }
    false
}

fn generate_road_actions(state: &ColonistState, p: usize, check_money: bool, out: &mut Vec<Action>) {
    if state.roads_left[p] == 0 {
        return;
    }
    if check_money && (state.hands[p][WOOD] < 1 || state.hands[p][BRICK] < 1) {
        return;
    }
    let exp = state.road_expandable_nodes(p);
    let occupied = state.roads[0] | state.roads[1];
    let mut seen_edges = 0u128;
    let mut m = exp;
    while m != 0 {
        let nid = m.trailing_zeros() as usize;
        m &= m - 1;
        let deg = NODE_DEGREE[nid] as usize;
        for i in 0..deg {
            let eid = NODE_EDGES[nid][i];
            let bit = 1u128 << eid;
            if (occupied & bit) == 0 && (seen_edges & bit) == 0 {
                seen_edges |= bit;
            }
        }
    }
    // Emit in canonical ascending edge ID order.
    let mut e = seen_edges;
    while e != 0 {
        let eid = e.trailing_zeros() as u8;
        e &= e - 1;
        out.push(Action::BuildRoad(eid));
    }
}

fn generate_settlement_actions(state: &ColonistState, p: usize, out: &mut Vec<Action>) {
    if state.setts_left[p] == 0 {
        return;
    }
    if state.hands[p][WOOD] < 1
        || state.hands[p][BRICK] < 1
        || state.hands[p][SHEEP] < 1
        || state.hands[p][WHEAT] < 1
    {
        return;
    }
    let mut legal = state.reachable_nodes_mask(p) & state.board_buildable;
    while legal != 0 {
        let nid = legal.trailing_zeros() as u8;
        legal &= legal - 1;
        out.push(Action::BuildSettlement(nid));
    }
}

fn generate_city_actions(state: &ColonistState, p: usize, out: &mut Vec<Action>) {
    if state.cities_left[p] == 0 || state.hands[p][WHEAT] < 2 || state.hands[p][ORE] < 3 {
        return;
    }
    let mut setts = state.settlements[p];
    while setts != 0 {
        let nid = setts.trailing_zeros() as u8;
        setts &= setts - 1;
        out.push(Action::BuildCity(nid));
    }
}

fn generate_maritime_trade_actions(state: &ColonistState, p: usize, out: &mut Vec<Action>) {
    let ports = state.player_ports_mask(p);
    let base_rate = if (ports & (1u8 << 5)) != 0 { 3u8 } else { 4u8 };
    for r_give in 0..5 {
        let rate = if (ports & (1u8 << r_give)) != 0 {
            2u8
        } else {
            base_rate
        };
        if state.hands[p][r_give] >= rate {
            for r_ask in 0..5 {
                if r_ask != r_give && state.bank[r_ask] > 0 {
                    out.push(Action::MaritimeTrade(r_give as u8, rate, r_ask as u8));
                }
            }
        }
    }
}

fn generate_robber_actions(state: &ColonistState, p: usize, out: &mut Vec<Action>) {
    let opp = 1 - p;
    let opp_has_cards = state.hand_total(opp) > 0;
    let opp_protected = state.friendly_robber && state.visible_vp[opp] < FRIENDLY_ROBBER_VP;

    let start_len = out.len();
    for tid in 0..NUM_TILES {
        if tid as u8 == state.robber_tile {
            continue;
        }
        let touches_opp = tile_has_player_building(state, tid, opp);
        if opp_protected && touches_opp {
            continue;
        }
        let victim = if touches_opp && opp_has_cards {
            opp as u8
        } else {
            NO_IDX
        };
        out.push(Action::MoveRobber(tid as u8, victim));
    }

    // Fallback if friendly robber filtered out every tile (matches Python robber_possibilities).
    if out.len() == start_len {
        for tid in 0..NUM_TILES {
            if tid as u8 == state.robber_tile {
                continue;
            }
            let touches_opp = tile_has_player_building(state, tid, opp);
            let victim = if touches_opp && opp_has_cards {
                opp as u8
            } else {
                NO_IDX
            };
            out.push(Action::MoveRobber(tid as u8, victim));
        }
    }
}

/// Optional forced stochastic outcomes for exact replay / parity testing against Python.
#[derive(Clone, Copy, Debug, Default)]
pub struct ForcedOutcome {
    pub roll_total: Option<u8>,
    pub dev_card: Option<u8>,
    pub robbed_resource: Option<u8>,
}

/// Apply `action` to `state` in-place using `rng` for stochastic events.
pub fn apply_action(state: &mut ColonistState, action: Action, rng: &mut FastRng) {
    apply_action_with_outcome(state, action, rng, ForcedOutcome::default());
}

/// Apply `action` to `state` in-place, optionally using `forced` outcomes for exact parity tests.
pub fn apply_action_with_outcome(
    state: &mut ColonistState,
    action: Action,
    rng: &mut FastRng,
    forced: ForcedOutcome,
) {
    let p = state.current_player as usize;
    let opp = 1 - p;

    match action {
        Action::EndTurn => {
            state.has_played_dev[p] = false;
            state.has_rolled[p] = false;
            for d in 0..4 {
                state.devs_owned_at_start[p][d] = state.devs_in_hand[p][d] > 0;
            }
            state.current_player = opp as u8;
            state.current_turn_player = opp as u8;
            state.num_turns += 1;
            state.prompt = Prompt::PlayTurn;
        }

        Action::BuildSettlement(nid) => {
            let n = nid as usize;
            state.settlements[p] |= 1u64 << n;
            state.board_buildable = clear_proximity(state.board_buildable, nid);
            state.setts_left[p] -= 1;
            state.visible_vp[p] += 1;
            state.actual_vp[p] += 1;

            if state.is_initial_build {
                state.last_initial_settlement[p] = nid;
                let num_setts = state.settlements[p].count_ones();
                if num_setts == 2 {
                    // Grant 1 starting card per adjacent non-desert land tile.
                    let tc = NODE_TILE_COUNT[n] as usize;
                    for i in 0..tc {
                        let tid = NODE_TILES[n][i] as usize;
                        let res = state.tile_resource[tid];
                        if res < 5 {
                            let r = res as usize;
                            if state.bank[r] > 0 {
                                state.bank[r] -= 1;
                                state.hands[p][r] += 1;
                                state.belief.add_known(p, r, 1);
                            }
                        }
                    }
                }
                state.prompt = Prompt::BuildInitialRoad;
            } else {
                // Pay cost (WOOD, BRICK, SHEEP, WHEAT) and replenish bank.
                for &r in &[WOOD, BRICK, SHEEP, WHEAT] {
                    state.hands[p][r] -= 1;
                    state.bank[r] += 1;
                    state.belief.sub_known(p, r, 1);
                }
                // Check if opponent's road was plowed (>= 2 opponent edges touching `nid`).
                let mut opp_edges = 0u8;
                let deg = NODE_DEGREE[n] as usize;
                for i in 0..deg {
                    let eid = NODE_EDGES[n][i];
                    if (state.roads[opp] & (1u128 << eid)) != 0 {
                        opp_edges += 1;
                    }
                }
                if opp_edges >= 2 {
                    state.update_longest_road(opp, true);
                }
            }
        }

        Action::BuildRoad(eid) => {
            debug_assert!((eid as usize) < NUM_EDGES);
            state.roads[p] |= 1u128 << eid;
            state.roads_left[p] -= 1;

            if state.is_initial_build {
                let total_setts =
                    state.settlements[0].count_ones() + state.settlements[1].count_ones();
                if total_setts == 1 {
                    // Seat 0 just finished 1st sett+road -> Seat 1 picks 1st.
                    state.current_player = 1;
                    state.current_turn_player = 1;
                    state.num_turns += 1;
                    state.prompt = Prompt::BuildInitialSettlement;
                } else if total_setts == 2 {
                    // Seat 1 just finished 1st sett+road -> Seat 1 immediately picks 2nd!
                    state.prompt = Prompt::BuildInitialSettlement;
                } else if total_setts == 3 {
                    // Seat 1 just finished 2nd sett+road -> Seat 0 picks 2nd.
                    state.current_player = 0;
                    state.current_turn_player = 0;
                    state.num_turns += 1;
                    state.prompt = Prompt::BuildInitialSettlement;
                } else {
                    // total_setts == 4: setup complete, Seat 0 starts PLAY_TURN!
                    state.is_initial_build = false;
                    state.prompt = Prompt::PlayTurn;
                }
            } else if state.is_road_building && state.free_roads_left > 0 {
                state.update_longest_road(p, true);
                state.free_roads_left -= 1;
                if state.free_roads_left == 0 || !has_any_buildable_road(state, p) {
                    state.is_road_building = false;
                    state.free_roads_left = 0;
                }
            } else {
                state.hands[p][WOOD] -= 1;
                state.hands[p][BRICK] -= 1;
                state.bank[WOOD] += 1;
                state.bank[BRICK] += 1;
                state.belief.sub_known(p, WOOD, 1);
                state.belief.sub_known(p, BRICK, 1);
                state.update_longest_road(p, true);
            }
        }

        Action::BuildCity(nid) => {
            let bit = 1u64 << nid;
            state.settlements[p] &= !bit;
            state.cities[p] |= bit;
            state.setts_left[p] += 1;
            state.cities_left[p] -= 1;
            state.visible_vp[p] += 1;
            state.actual_vp[p] += 1;
            state.hands[p][WHEAT] -= 2;
            state.hands[p][ORE] -= 3;
            state.bank[WHEAT] += 2;
            state.bank[ORE] += 3;
            state.belief.sub_known(p, WHEAT, 2);
            state.belief.sub_known(p, ORE, 3);
        }

        Action::BuyDevCard => {
            state.hands[p][SHEEP] -= 1;
            state.hands[p][WHEAT] -= 1;
            state.hands[p][ORE] -= 1;
            state.bank[SHEEP] += 1;
            state.bank[WHEAT] += 1;
            state.bank[ORE] += 1;
            state.belief.sub_known(p, SHEEP, 1);
            state.belief.sub_known(p, WHEAT, 1);
            state.belief.sub_known(p, ORE, 1);

            let card = if let Some(c) = forced.dev_card {
                // Remove one occurrence of `c` from `dev_deck[..dev_deck_len]`.
                let len = state.dev_deck_len as usize;
                for i in (0..len).rev() {
                    if state.dev_deck[i] == c {
                        state.dev_deck.swap(i, len - 1);
                        break;
                    }
                }
                state.dev_deck_len = state.dev_deck_len.saturating_sub(1);
                c as usize
            } else {
                state.dev_deck_len -= 1;
                state.dev_deck[state.dev_deck_len as usize] as usize
            };

            state.devs_in_hand[p][card] += 1;
            if card == DEV_VP {
                state.actual_vp[p] += 1;
            }
        }

        Action::Roll => {
            state.has_rolled[p] = true;
            let total = if let Some(t) = forced.roll_total {
                if state.balanced_dice_mode {
                    state.dice.record_observed_total(t, p);
                }
                t
            } else if state.balanced_dice_mode {
                state.dice.throw_dice(p, rng)
            } else {
                (rng.gen_range(6) as u8 + 1) + (rng.gen_range(6) as u8 + 1)
            };

            if total == 7 {
                let mut d0 = 0u8;
                let mut d1 = 0u8;
                let c0 = state.hand_total(0);
                let c1 = state.hand_total(1);
                if c0 > state.discard_limit {
                    d0 = c0 / 2;
                }
                if c1 > state.discard_limit {
                    d1 = c1 / 2;
                }
                state.discard_counts = [d0, d1];
                if d0 > 0 {
                    state.current_player = 0;
                    state.prompt = Prompt::Discard;
                } else if d1 > 0 {
                    state.current_player = 1;
                    state.prompt = Prompt::Discard;
                } else {
                    state.prompt = Prompt::MoveRobber;
                }
            } else {
                yield_resources(state, total);
                state.prompt = Prompt::PlayTurn;
            }
        }

        Action::Discard(res) => {
            let r = res as usize;
            state.hands[p][r] -= 1;
            state.bank[r] += 1;
            // Strictly ignore discarded card identity in public belief (Colonist rule)!
            state.belief.on_unknown_discard(p);
            state.discard_counts[p] -= 1;

            if state.discard_counts[p] == 0 {
                if p == 0 && state.discard_counts[1] > 0 {
                    state.current_player = 1;
                } else {
                    state.current_player = state.current_turn_player;
                    state.discard_counts = [0, 0];
                    state.prompt = Prompt::MoveRobber;
                }
            }
        }

        Action::MoveRobber(tid, victim) => {
            state.robber_tile = tid;
            if victim != NO_IDX {
                let v = victim as usize;
                let v_tot = state.hand_total(v);
                if v_tot > 0 {
                    let stolen = if let Some(sr) = forced.robbed_resource {
                        sr as usize
                    } else {
                        // Uniform random card from victim's hand.
                        let mut pick = rng.gen_range(v_tot as usize) as u8;
                        let mut res = 4usize;
                        for r in 0..5 {
                            if pick < state.hands[v][r] {
                                res = r;
                                break;
                            }
                            pick -= state.hands[v][r];
                        }
                        res
                    };
                    state.hands[v][stolen] -= 1;
                    state.hands[p][stolen] += 1;
                    state.belief.on_unknown_steal(p, v);
                }
            }
            state.prompt = Prompt::PlayTurn;
        }

        Action::PlayKnight => {
            state.devs_in_hand[p][DEV_KNIGHT] -= 1;
            state.has_played_dev[p] = true;
            state.devs_played[p][DEV_KNIGHT] += 1;
            state.update_largest_army(p);
            state.prompt = Prompt::MoveRobber;
        }

        Action::PlayYearOfPlenty(r1, r2) => {
            state.devs_in_hand[p][DEV_YOP] -= 1;
            state.has_played_dev[p] = true;
            state.devs_played[p][DEV_YOP] += 1;
            let i1 = r1 as usize;
            state.bank[i1] -= 1;
            state.hands[p][i1] += 1;
            state.belief.add_known(p, i1, 1);
            if r2 != NO_IDX {
                let i2 = r2 as usize;
                state.bank[i2] -= 1;
                state.hands[p][i2] += 1;
                state.belief.add_known(p, i2, 1);
            }
            state.prompt = Prompt::PlayTurn;
        }

        Action::PlayMonopoly(res) => {
            let r = res as usize;
            state.devs_in_hand[p][DEV_MONOPOLY] -= 1;
            state.has_played_dev[p] = true;
            state.devs_played[p][DEV_MONOPOLY] += 1;
            let stolen = state.hands[opp][r];
            if stolen > 0 {
                state.hands[opp][r] = 0;
                state.hands[p][r] += stolen;
                state.belief.sub_known(opp, r, stolen);
                state.belief.expected[opp][r] = 0.0;
                state.belief.renormalize(opp);
                state.belief.add_known(p, r, stolen);
            } else {
                // Publicly reveals opponent holds 0 of resource `r`!
                state.belief.expected[opp][r] = 0.0;
                state.belief.renormalize(opp);
            }
            state.prompt = Prompt::PlayTurn;
        }

        Action::PlayRoadBuilding => {
            state.devs_in_hand[p][DEV_ROAD_BUILDING] -= 1;
            state.has_played_dev[p] = true;
            state.devs_played[p][DEV_ROAD_BUILDING] += 1;
            state.is_road_building = true;
            state.free_roads_left = 2;
            state.prompt = Prompt::PlayTurn;
        }

        Action::MaritimeTrade(r_give, rate, r_ask) => {
            let g = r_give as usize;
            let a = r_ask as usize;
            state.hands[p][g] -= rate;
            state.bank[g] += rate;
            state.hands[p][a] += 1;
            state.bank[a] -= 1;
            state.belief.sub_known(p, g, rate);
            state.belief.add_known(p, a, 1);
            state.prompt = Prompt::PlayTurn;
        }
    }

    state.check_winner();
}

/// Distribute dice-roll resources with exact Catan bank-depletion rule.
fn yield_resources(state: &mut ColonistState, number: u8) {
    let mut payout = [[0u8; 5]; 2];
    let mut totals = [0u8; 5];

    for tid in 0..NUM_TILES {
        if state.tile_number[tid] != number || tid as u8 == state.robber_tile {
            continue;
        }
        let res = state.tile_resource[tid];
        if res >= 5 {
            continue;
        }
        let r = res as usize;
        for &nid in TILE_NODES[tid].iter() {
            let bit = 1u64 << nid;
            if (state.settlements[0] & bit) != 0 {
                payout[0][r] += 1;
                totals[r] += 1;
            } else if (state.cities[0] & bit) != 0 {
                payout[0][r] += 2;
                totals[r] += 2;
            } else if (state.settlements[1] & bit) != 0 {
                payout[1][r] += 1;
                totals[r] += 1;
            } else if (state.cities[1] & bit) != 0 {
                payout[1][r] += 2;
                totals[r] += 2;
            }
        }
    }

    for r in 0..5 {
        if totals[r] > 0 && totals[r] <= state.bank[r] {
            state.bank[r] -= totals[r];
            if payout[0][r] > 0 {
                state.hands[0][r] += payout[0][r];
                state.belief.add_known(0, r, payout[0][r]);
            }
            if payout[1][r] > 0 {
                state.hands[1][r] += payout[1][r];
                state.belief.add_known(1, r, payout[1][r]);
            }
        }
    }
}

/// Helper: verify whether `eid` connects to `nid`.
#[inline]
pub fn edge_touches_node(eid: u8, nid: u8) -> bool {
    let (u, v) = EDGES[eid as usize];
    u == nid || v == nid
}
