//! Compact `Copy` Colonist 1v1 game state, exact bitmask longest road, and hidden-info-safe belief.

use crate::dice::{BalancedDice, FastRng};
use crate::topology::{
    BASE_SPIRAL_NUMBERS, EDGES, NODE_DEGREE, NODE_NEIGHBORS, NODE_PROXIMITY_MASK, NODE_TILES,
    NODE_TILE_COUNT, NO_IDX, NUM_NODES, NUM_PORTS, NUM_TILES, PORT_NODES, SPIRAL_TILE_ORDER,
    TILE_NODES,
};

pub const WOOD: usize = 0;
pub const BRICK: usize = 1;
pub const SHEEP: usize = 2;
pub const WHEAT: usize = 3;
pub const ORE: usize = 4;
pub const DESERT: u8 = 5;
pub const PORT_3TO1: u8 = 5;

pub const DEV_KNIGHT: usize = 0;
pub const DEV_YOP: usize = 1;
pub const DEV_MONOPOLY: usize = 2;
pub const DEV_ROAD_BUILDING: usize = 3;
pub const DEV_VP: usize = 4;

pub const VPS_TO_WIN: u8 = 15;
pub const DISCARD_LIMIT: u8 = 9;
pub const FRIENDLY_ROBBER_VP: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Prompt {
    BuildInitialSettlement = 0,
    BuildInitialRoad = 1,
    PlayTurn = 2,
    Discard = 3,
    MoveRobber = 4,
}

/// Compact 4-byte Copy action representation covering every Colonist 1v1 action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    Roll,
    EndTurn,
    BuildSettlement(u8),
    BuildRoad(u8),
    BuildCity(u8),
    BuyDevCard,
    PlayKnight,
    PlayRoadBuilding,
    PlayMonopoly(u8),
    /// `(res1, res2)` where `res2 == 255` means 1-card YoP (bank scarcity).
    PlayYearOfPlenty(u8, u8),
    /// `(give_res, give_rate, ask_res)` where `give_rate` is 2, 3, or 4.
    MaritimeTrade(u8, u8, u8),
    Discard(u8),
    /// `(tile_id, steal_player)` where `steal_player` is `0`, `1`, or `255` (none).
    MoveRobber(u8, u8),
}

/// Exact public card-counting belief for one viewer (strictly hidden-info-safe).
#[derive(Clone, Copy, Debug)]
pub struct PublicBelief {
    /// Expected resource counts for each player `[player][resource]`.
    /// Note: for any viewer `v`, `expected[1 - v]` depends ONLY on public events.
    pub expected: [[f32; 5]; 2],
    pub total_cards: [u8; 2],
    pub is_exact: [bool; 2],
}

impl PublicBelief {
    pub fn new() -> Self {
        Self {
            expected: [[0.0; 5]; 2],
            total_cards: [0; 2],
            is_exact: [true; 2],
        }
    }

    #[inline]
    pub fn add_known(&mut self, p: usize, r: usize, amt: u8) {
        self.expected[p][r] += amt as f32;
        self.total_cards[p] = self.total_cards[p].saturating_add(amt);
    }

    #[inline]
    pub fn sub_known(&mut self, p: usize, r: usize, amt: u8) {
        self.expected[p][r] = (self.expected[p][r] - amt as f32).max(0.0);
        self.total_cards[p] = self.total_cards[p].saturating_sub(amt);
        self.renormalize(p);
    }

    /// Opponent discarded 1 card of UNKNOWN identity (Colonist.io rule: identity hidden!).
    #[inline]
    pub fn on_unknown_discard(&mut self, p: usize) {
        if self.total_cards[p] == 0 {
            return;
        }
        let old_total = self.total_cards[p] as f32;
        self.total_cards[p] -= 1;
        let scale = (self.total_cards[p] as f32) / old_total;
        for r in 0..5 {
            self.expected[p][r] *= scale;
        }
        self.is_exact[p] = false;
    }

    /// Public steal of 1 unknown card from `victim` to `thief` (when viewer is neither or observing).
    #[inline]
    pub fn on_unknown_steal(&mut self, thief: usize, victim: usize) {
        if self.total_cards[victim] == 0 {
            return;
        }
        let v_tot = self.total_cards[victim] as f32;
        let mut probs = [0.0f32; 5];
        for r in 0..5 {
            probs[r] = self.expected[victim][r] / v_tot;
            self.expected[victim][r] = (self.expected[victim][r] - probs[r]).max(0.0);
            self.expected[thief][r] += probs[r];
        }
        self.total_cards[victim] -= 1;
        self.total_cards[thief] = self.total_cards[thief].saturating_add(1);
        self.is_exact[victim] = false;
        self.is_exact[thief] = false;
        self.renormalize(victim);
        self.renormalize(thief);
    }

    #[inline]
    pub fn renormalize(&mut self, p: usize) {
        let target = self.total_cards[p] as f32;
        if target <= 0.0 {
            self.expected[p] = [0.0; 5];
            return;
        }
        let sum: f32 = self.expected[p].iter().sum();
        if sum > 1e-6 {
            let scale = target / sum;
            for r in 0..5 {
                self.expected[p][r] *= scale;
            }
        } else {
            let u = target * 0.2;
            self.expected[p] = [u; 5];
        }
    }
}

/// Complete, stack-allocated, `Copy` Colonist 1v1 game state (~480 bytes).
#[derive(Clone, Copy, Debug)]
pub struct ColonistState {
    // Static map layout (per game)
    pub tile_resource: [u8; NUM_TILES],
    pub tile_number: [u8; NUM_TILES],
    pub port_resource: [u8; NUM_PORTS],
    pub node_port: [u8; NUM_NODES],

    // Board bitmasks
    pub settlements: [u64; 2],
    pub cities: [u64; 2],
    pub roads: [u128; 2],
    pub board_buildable: u64,
    pub robber_tile: u8,
    pub last_initial_settlement: [u8; 2],

    // Player hands, devs, pieces, scores
    pub hands: [[u8; 5]; 2],
    pub devs_in_hand: [[u8; 5]; 2],
    pub devs_played: [[u8; 4]; 2],
    pub devs_owned_at_start: [[bool; 4]; 2],
    pub visible_vp: [u8; 2],
    pub actual_vp: [u8; 2],
    pub roads_left: [u8; 2],
    pub setts_left: [u8; 2],
    pub cities_left: [u8; 2],
    pub road_len: [u8; 2],
    pub longest_road_holder: u8,
    pub longest_road_len: u8,
    pub largest_army_holder: u8,
    pub largest_army_len: u8,

    // Bank & dev deck
    pub bank: [u8; 5],
    pub dev_deck: [u8; 25],
    pub dev_deck_len: u8,

    // Turn & prompt state
    pub current_player: u8,
    pub current_turn_player: u8,
    pub prompt: Prompt,
    pub is_initial_build: bool,
    pub has_rolled: [bool; 2],
    pub has_played_dev: [bool; 2],
    pub is_road_building: bool,
    pub free_roads_left: u8,
    pub discard_counts: [u8; 2],
    pub num_turns: u16,
    pub winner: u8,

    // Rules config
    pub vps_to_win: u8,
    pub discard_limit: u8,
    pub friendly_robber: bool,
    pub balanced_dice_mode: bool,

    // Balanced dice & public card counter
    pub dice: BalancedDice,
    pub belief: PublicBelief,
}

impl ColonistState {
    /// Construct a fresh Colonist 1v1 game from `seed` with official spiral BASE map.
    pub fn new(seed: u64) -> Self {
        let mut rng = FastRng::new(seed);

        let mut tile_res: [u8; NUM_TILES] = [
            0, 0, 0, 0, // 4 WOOD
            1, 1, 1, // 3 BRICK
            2, 2, 2, 2, // 4 SHEEP
            3, 3, 3, 3, // 4 WHEAT
            4, 4, 4, // 3 ORE
            DESERT,
        ];
        rng.shuffle(&mut tile_res);

        let mut tile_num = [0u8; NUM_TILES];
        let mut robber_tile = 0u8;
        let mut spiral_i = 0usize;
        for &tid in SPIRAL_TILE_ORDER.iter() {
            let t = tid as usize;
            if tile_res[t] == DESERT {
                tile_num[t] = 0;
                robber_tile = tid;
            } else {
                tile_num[t] = BASE_SPIRAL_NUMBERS[spiral_i];
                spiral_i += 1;
            }
        }

        let mut port_res: [u8; NUM_PORTS] = [
            0, 1, 2, 3, 4, PORT_3TO1, PORT_3TO1, PORT_3TO1, PORT_3TO1,
        ];
        rng.shuffle(&mut port_res);

        let mut node_port = [NO_IDX; NUM_NODES];
        for (p_idx, &(na, nb)) in PORT_NODES.iter().enumerate() {
            node_port[na as usize] = port_res[p_idx];
            node_port[nb as usize] = port_res[p_idx];
        }

        let mut dev_deck = [0u8; 25];
        let mut k = 0usize;
        for _ in 0..14 {
            dev_deck[k] = DEV_KNIGHT as u8;
            k += 1;
        }
        for _ in 0..2 {
            dev_deck[k] = DEV_YOP as u8;
            k += 1;
        }
        for _ in 0..2 {
            dev_deck[k] = DEV_MONOPOLY as u8;
            k += 1;
        }
        for _ in 0..2 {
            dev_deck[k] = DEV_ROAD_BUILDING as u8;
            k += 1;
        }
        for _ in 0..5 {
            dev_deck[k] = DEV_VP as u8;
            k += 1;
        }
        rng.shuffle(&mut dev_deck);

        Self {
            tile_resource: tile_res,
            tile_number: tile_num,
            port_resource: port_res,
            node_port,
            settlements: [0; 2],
            cities: [0; 2],
            roads: [0; 2],
            board_buildable: (1u64 << NUM_NODES) - 1,
            robber_tile,
            last_initial_settlement: [NO_IDX; 2],
            hands: [[0; 5]; 2],
            devs_in_hand: [[0; 5]; 2],
            devs_played: [[0; 4]; 2],
            devs_owned_at_start: [[false; 4]; 2],
            visible_vp: [0; 2],
            actual_vp: [0; 2],
            roads_left: [15; 2],
            setts_left: [5; 2],
            cities_left: [4; 2],
            road_len: [0; 2],
            longest_road_holder: NO_IDX,
            longest_road_len: 0,
            largest_army_holder: NO_IDX,
            largest_army_len: 0,
            bank: [19; 5],
            dev_deck,
            dev_deck_len: 25,
            current_player: 0,
            current_turn_player: 0,
            prompt: Prompt::BuildInitialSettlement,
            is_initial_build: true,
            has_rolled: [false; 2],
            has_played_dev: [false; 2],
            is_road_building: false,
            free_roads_left: 0,
            discard_counts: [0; 2],
            num_turns: 0,
            winner: NO_IDX,
            vps_to_win: VPS_TO_WIN,
            discard_limit: DISCARD_LIMIT,
            friendly_robber: true,
            balanced_dice_mode: true,
            dice: BalancedDice::new(),
            belief: PublicBelief::new(),
        }
    }

    #[inline]
    pub fn hand_total(&self, p: usize) -> u8 {
        self.hands[p][0]
            + self.hands[p][1]
            + self.hands[p][2]
            + self.hands[p][3]
            + self.hands[p][4]
    }

    #[inline]
    pub fn dev_in_hand_total(&self, p: usize) -> u8 {
        self.devs_in_hand[p][0]
            + self.devs_in_hand[p][1]
            + self.devs_in_hand[p][2]
            + self.devs_in_hand[p][3]
            + self.devs_in_hand[p][4]
    }

    #[inline]
    pub fn buildings_mask(&self, p: usize) -> u64 {
        self.settlements[p] | self.cities[p]
    }

    /// Bitmask of port resources owned by `p`: bits 0..4 = 2:1 res, bit 5 = 3:1 port.
    #[inline]
    pub fn player_ports_mask(&self, p: usize) -> u8 {
        let mut mask = 0u8;
        let mut b = self.buildings_mask(p);
        while b != 0 {
            let nid = b.trailing_zeros() as usize;
            b &= b - 1;
            let pr = self.node_port[nid];
            if pr != NO_IDX {
                mask |= 1u8 << pr;
            }
        }
        mask
    }

    /// Bitmask of nodes reachable by `p` (own buildings + endpoints of own roads,
    /// excluding enemy-occupied nodes as pass-through).
    #[inline]
    pub fn reachable_nodes_mask(&self, p: usize) -> u64 {
        let mut nodes = self.buildings_mask(p);
        let mut rmask = self.roads[p];
        while rmask != 0 {
            let eid = rmask.trailing_zeros() as usize;
            rmask &= rmask - 1;
            let (u, v) = EDGES[eid];
            nodes |= (1u64 << u) | (1u64 << v);
        }
        nodes
    }

    /// Bitmask of legal nodes where `p` can expand a road from (excludes enemy-occupied nodes).
    #[inline]
    pub fn road_expandable_nodes(&self, p: usize) -> u64 {
        let opp_buildings = self.buildings_mask(1 - p);
        self.reachable_nodes_mask(p) & !opp_buildings
    }

    /// Exact bitmask longest acyclic road length for `p` (handles opponent settlement splits).
    pub fn compute_longest_road(&self, p: usize) -> u8 {
        let my_roads = self.roads[p];
        if my_roads == 0 {
            return 0;
        }
        let opp_buildings = self.buildings_mask(1 - p);

        // Build tiny per-node incident road adjacency (max degree 3!)
        let mut adj_nb = [[NO_IDX; 3]; NUM_NODES];
        let mut adj_eid = [[NO_IDX; 3]; NUM_NODES];
        let mut deg = [0u8; NUM_NODES];
        let mut active_nodes = 0u64;

        let mut rmask = my_roads;
        while rmask != 0 {
            let eid = rmask.trailing_zeros() as usize;
            rmask &= rmask - 1;
            let (u, v) = EDGES[eid];
            let ui = u as usize;
            let vi = v as usize;
            let du = deg[ui] as usize;
            adj_nb[ui][du] = v;
            adj_eid[ui][du] = eid as u8;
            deg[ui] += 1;
            let dv = deg[vi] as usize;
            adj_nb[vi][dv] = u;
            adj_eid[vi][dv] = eid as u8;
            deg[vi] += 1;
            active_nodes |= (1u64 << u) | (1u64 << v);
        }

        // Exact DFS with 128-bit visited-edge bitmask.
        fn dfs(
            node: usize,
            used_edges: u128,
            opp_buildings: u64,
            adj_nb: &[[u8; 3]; NUM_NODES],
            adj_eid: &[[u8; 3]; NUM_NODES],
            deg: &[u8; NUM_NODES],
        ) -> u8 {
            let mut best = 0u8;
            let d = deg[node] as usize;
            for i in 0..d {
                let eid = adj_eid[node][i];
                let bit = 1u128 << eid;
                if (used_edges & bit) != 0 {
                    continue;
                }
                let nxt = adj_nb[node][i] as usize;
                if (opp_buildings & (1u64 << nxt)) != 0 {
                    // The edge counts even when the trail ends at an opposing building.
                    best = best.max(1);
                    continue;
                }
                let sub = 1 + dfs(nxt, used_edges | bit, opp_buildings, adj_nb, adj_eid, deg);
                if sub > best {
                    best = sub;
                }
            }
            best
        }

        let mut best_len = 0u8;
        let mut nodes = active_nodes;
        while nodes != 0 {
            let n = nodes.trailing_zeros() as usize;
            nodes &= nodes - 1;
            let len = dfs(n, 0u128, opp_buildings, &adj_nb, &adj_eid, &deg);
            if len > best_len {
                best_len = len;
            }
        }
        best_len
    }

    /// Recompute longest road holder and update +/-2 VP awards (exact Catan/Python rules).
    pub fn update_longest_road(&mut self, changed_player: usize, check_both: bool) {
        let prev_holder = self.longest_road_holder;
        self.road_len[changed_player] = self.compute_longest_road(changed_player);
        if check_both {
            let other = 1 - changed_player;
            self.road_len[other] = self.compute_longest_road(other);
        }

        let l0 = self.road_len[0];
        let l1 = self.road_len[1];
        let new_holder = if prev_holder == NO_IDX {
            if l0 >= 5 && l0 > l1 {
                0
            } else if l1 >= 5 && l1 > l0 {
                1
            } else {
                NO_IDX
            }
        } else {
            let cur = prev_holder as usize;
            let opp = 1 - cur;
            let cur_len = self.road_len[cur];
            let opp_len = self.road_len[opp];
            if cur_len >= 5 && cur_len >= opp_len {
                cur as u8
            } else if opp_len >= 5 && opp_len > cur_len {
                opp as u8
            } else if cur_len < 5 && opp_len < 5 {
                NO_IDX
            } else {
                // Tie >= 5 after plowing: nobody holds it (or previous lost it).
                NO_IDX
            }
        };

        self.longest_road_holder = new_holder;
        self.longest_road_len = if new_holder == NO_IDX {
            0
        } else {
            self.road_len[new_holder as usize]
        };

        if prev_holder != new_holder {
            if prev_holder != NO_IDX {
                let ph = prev_holder as usize;
                self.visible_vp[ph] = self.visible_vp[ph].saturating_sub(2);
                self.actual_vp[ph] = self.actual_vp[ph].saturating_sub(2);
            }
            if new_holder != NO_IDX {
                let nh = new_holder as usize;
                self.visible_vp[nh] += 2;
                self.actual_vp[nh] += 2;
            }
        }
    }

    /// Recompute largest army award after `p` plays a Knight.
    pub fn update_largest_army(&mut self, p: usize) {
        let knights = self.devs_played[p][DEV_KNIGHT];
        if knights < 3 {
            return;
        }
        let prev = self.largest_army_holder;
        if prev == NO_IDX {
            self.largest_army_holder = p as u8;
            self.largest_army_len = knights;
            self.visible_vp[p] += 2;
            self.actual_vp[p] += 2;
        } else if prev as usize == p {
            self.largest_army_len = knights;
        } else if knights > self.largest_army_len {
            let ph = prev as usize;
            self.visible_vp[ph] = self.visible_vp[ph].saturating_sub(2);
            self.actual_vp[ph] = self.actual_vp[ph].saturating_sub(2);
            self.largest_army_holder = p as u8;
            self.largest_army_len = knights;
            self.visible_vp[p] += 2;
            self.actual_vp[p] += 2;
        }
    }

    #[inline]
    pub fn check_winner(&mut self) {
        if self.winner != NO_IDX {
            return;
        }
        if self.actual_vp[0] >= self.vps_to_win {
            self.winner = 0;
        } else if self.actual_vp[1] >= self.vps_to_win {
            self.winner = 1;
        }
    }

    /// STRICTLY HIDDEN-INFORMATION-SAFE DETERMINIZATION for `viewer` (`0` or `1`).
    /// Overwrites opponent's hidden hand, opponent's hidden dev cards, opponent's
    /// hidden actual VPs, and unseen dev-deck order strictly from public information!
    /// Never reads opponent private state.
    pub fn determinize_for_viewer(&self, viewer: usize, rng: &mut FastRng) -> Self {
        let mut sim = *self;
        let opp = 1 - viewer;

        // 1. Sample opponent integer hand from public belief summing to public total_cards.
        let opp_total = sim.hand_total(opp); // public counter!
        let mut opp_hand = [0u8; 5];
        if opp_total > 0 {
            let mut weights = sim.belief.expected[opp];
            let sum_w: f32 = weights.iter().sum();
            if sum_w <= 1e-6 {
                weights = [1.0; 5];
            }
            if sim.belief.is_exact[opp] {
                // Exact belief: deterministic rounding.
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
            } else {
                // Probabilistic sample matching public belief weights.
                let mut rem_w = weights;
                for _ in 0..opp_total {
                    let s: f32 = rem_w.iter().sum();
                    let r = if s <= 1e-6 {
                        rng.gen_range(5)
                    } else {
                        let mut t = (rng.next_f64() as f32) * s;
                        let mut pick = 4usize;
                        for k in 0..5 {
                            if t <= rem_w[k] {
                                pick = k;
                                break;
                            }
                            t -= rem_w[k];
                        }
                        pick
                    };
                    opp_hand[r] += 1;
                    // Shrink sampled bucket weight slightly (without-replacement feel).
                    rem_w[r] = (rem_w[r] - 0.85).max(0.05);
                }
            }
        }
        sim.hands[opp] = opp_hand;

        // 2. Reconstruct the unseen dev-card pool strictly from public counts + viewer's own hand:
        //    total_pool = [14, 2, 2, 2, 5] - played[0] - played[1] - viewer_in_hand.
        let base_pool = [14u8, 2, 2, 2, 5];
        let mut unseen = [0u8; 25];
        let mut unseen_len = 0usize;
        for d in 0..5 {
            let played = if d < 4 {
                sim.devs_played[0][d] + sim.devs_played[1][d]
            } else {
                0
            };
            let used = played + sim.devs_in_hand[viewer][d];
            let rem = base_pool[d].saturating_sub(used);
            for _ in 0..rem {
                if unseen_len < 25 {
                    unseen[unseen_len] = d as u8;
                    unseen_len += 1;
                }
            }
        }
        rng.shuffle(&mut unseen[..unseen_len]);

        // Deal `opp_dev_count` cards to opponent from shuffled unseen pool, rest go to dev_deck.
        let opp_dev_count = sim.dev_in_hand_total(opp) as usize;
        sim.devs_in_hand[opp] = [0; 5];
        let deal = opp_dev_count.min(unseen_len);
        for i in 0..deal {
            sim.devs_in_hand[opp][unseen[i] as usize] += 1;
        }
        let deck_rem = unseen_len.saturating_sub(deal);
        sim.dev_deck = [0; 25];
        for i in 0..deck_rem {
            sim.dev_deck[i] = unseen[deal + i];
        }
        sim.dev_deck_len = deck_rem as u8;

        // Opponent's owned-at-start: assume any non-VP card they hold could be playable next turn.
        for d in 0..4 {
            sim.devs_owned_at_start[opp][d] = sim.devs_in_hand[opp][d] > 0;
        }
        // Recompute opponent actual VP strictly from public visible VP + sampled hidden VP cards.
        sim.actual_vp[opp] = sim.visible_vp[opp] + sim.devs_in_hand[opp][DEV_VP];

        // Ensure bank consistency (bank + hands[0] + hands[1] <= 19, clamp >= 0).
        for r in 0..5 {
            let in_hands = sim.hands[0][r].saturating_add(sim.hands[1][r]);
            sim.bank[r] = 19u8.saturating_sub(in_hands);
        }

        sim
    }

    /// Deterministic, zero-variance, strictly hidden-info-safe opponent state for Exact Expectimax.
    /// Uses largest-remainder integer rounding of `belief.expected[opp]` and wipes all hidden
    /// opponent dev identities & hidden VPs (never reads opponent private state!).
    pub fn determinize_expected_for_viewer(&self, viewer: usize) -> Self {
        let mut sim = *self;
        let opp = 1 - viewer;

        // 1. Deterministic largest-remainder integer allocation of public opponent hand count.
        let opp_total = sim.hand_total(opp);
        let mut opp_hand = [0u8; 5];
        if opp_total > 0 {
            let mut weights = sim.belief.expected[opp];
            let sum_w: f32 = weights.iter().sum();
            if sum_w <= 1e-6 {
                let u = (opp_total as f32) * 0.2;
                weights = [u; 5];
            } else {
                let scale = (opp_total as f32) / sum_w;
                for r in 0..5 {
                    weights[r] *= scale;
                }
            }
            let mut rem = opp_total as i32;
            let mut fracs = [(0.0f32, 0usize); 5];
            for r in 0..5 {
                let fl = (weights[r].floor() as i32).max(0).min(rem);
                opp_hand[r] = fl as u8;
                rem -= fl;
                fracs[r] = (weights[r] - (fl as f32), r);
            }
            fracs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then_with(|| a.1.cmp(&b.1)));
            for &(_, r) in fracs.iter().take(rem.max(0) as usize) {
                opp_hand[r] += 1;
            }
        }
        sim.hands[opp] = opp_hand;

        // 2. Wipe opponent hidden dev identities & hidden VPs while keeping public counts.
        let opp_devs = sim.dev_in_hand_total(opp);
        sim.devs_in_hand[opp] = [0; 5];
        sim.devs_in_hand[opp][DEV_KNIGHT] = opp_devs;
        sim.devs_owned_at_start[opp] = [false; 4];
        // Do not assume opponent plays an unconfirmed hidden knight during 1-turn expectimax.
        sim.actual_vp[opp] = sim.visible_vp[opp];

        // 3. Canonicalize bank & unseen dev deck.
        for r in 0..5 {
            let in_hands = sim.hands[0][r].saturating_add(sim.hands[1][r]);
            sim.bank[r] = 19u8.saturating_sub(in_hands);
        }
        sim
    }

    /// Precompute effective production per resource `[WOOD..ORE]` for `p` (`consider_robber`).
    #[inline]
    pub fn effective_production(&self, p: usize, consider_robber: bool) -> [f32; 5] {
        let mut prod = [0.0f32; 5];
        let mut setts = self.settlements[p];
        while setts != 0 {
            let nid = setts.trailing_zeros() as usize;
            setts &= setts - 1;
            let tc = NODE_TILE_COUNT[nid] as usize;
            for i in 0..tc {
                let tid = NODE_TILES[nid][i] as usize;
                if consider_robber && tid as u8 == self.robber_tile {
                    continue;
                }
                let res = self.tile_resource[tid];
                if res < 5 {
                    prod[res as usize] += crate::topology::number_probability(self.tile_number[tid]);
                }
            }
        }
        let mut cits = self.cities[p];
        while cits != 0 {
            let nid = cits.trailing_zeros() as usize;
            cits &= cits - 1;
            let tc = NODE_TILE_COUNT[nid] as usize;
            for i in 0..tc {
                let tid = NODE_TILES[nid][i] as usize;
                if consider_robber && tid as u8 == self.robber_tile {
                    continue;
                }
                let res = self.tile_resource[tid];
                if res < 5 {
                    prod[res as usize] +=
                        2.0 * crate::topology::number_probability(self.tile_number[tid]);
                }
            }
        }
        prod
    }
}

/// Helper: check if `node` touches any tile owned by `player`.
#[inline]
pub fn tile_has_player_building(state: &ColonistState, tid: usize, p: usize) -> bool {
    let b = state.buildings_mask(p);
    for &nid in TILE_NODES[tid].iter() {
        if (b & (1u64 << nid)) != 0 {
            return true;
        }
    }
    false
}

/// Helper: check if `node` is adjacent to a given `node_id`.
#[inline]
pub fn is_neighbor(u: u8, v: u8) -> bool {
    let deg = NODE_DEGREE[u as usize] as usize;
    for i in 0..deg {
        if NODE_NEIGHBORS[u as usize][i] == v {
            return true;
        }
    }
    false
}

/// Helper: get the two endpoints of an edge ID.
#[inline]
pub fn edge_endpoints(eid: u8) -> (u8, u8) {
    EDGES[eid as usize]
}

/// Helper: check if a settlement at `nid` is valid given `board_buildable`.
#[inline]
pub fn clear_proximity(board_buildable: u64, nid: u8) -> u64 {
    board_buildable & !NODE_PROXIMITY_MASK[nid as usize]
}
