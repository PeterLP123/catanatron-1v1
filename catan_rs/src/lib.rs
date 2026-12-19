//! PyO3 Python bindings for the `catan_rs` Colonist 1v1 engine, planner, and belief rollouts.

pub mod actions;
pub mod dice;
pub mod nnue;
pub mod planner;
pub mod state;
pub mod topology;

use std::time::Instant;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use rayon::prelude::*;

use crate::actions::{apply_action, apply_action_with_outcome, generate_actions, ForcedOutcome};
use crate::dice::FastRng;
use crate::nnue::{
    choose_hybrid_action, choose_hybrid_expectimax_action, collect_one_opening_rct_game,
    collect_one_selfplay_game, extract_features, play_hybrid_pair, HybridEval, NnueNet,
    NNUE_FEATURES,
};
use crate::planner::{
    choose_fast_rollout_action, choose_planner_action, choose_planner_action_params,
    choose_rollout_action, evaluate_belief_rollouts, leaf_value, play_expectimax_vs_p_pair,
    play_params_vs_params_pair, play_planner_game, play_rollout_vs_p_pair, play_split_params_pair,
    LeafParams, RolloutConfig,
};
use crate::state::{
    Action, ColonistState, Prompt, DESERT, DEV_KNIGHT, DEV_MONOPOLY, DEV_ROAD_BUILDING, DEV_VP,
    DEV_YOP, PORT_3TO1,
};
use crate::topology::{find_edge_id, find_tile_id, EDGES, NO_IDX, PORT_NODES, TILE_COORDS};

const RES_NAMES: [&str; 5] = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"];
const DEV_NAMES: [&str; 5] = [
    "KNIGHT",
    "YEAR_OF_PLENTY",
    "MONOPOLY",
    "ROAD_BUILDING",
    "VICTORY_POINT",
];

fn res_name_to_idx(name: &str) -> PyResult<u8> {
    match name {
        "WOOD" => Ok(0),
        "BRICK" => Ok(1),
        "SHEEP" => Ok(2),
        "WHEAT" => Ok(3),
        "ORE" => Ok(4),
        _ => Err(PyValueError::new_err(format!("Unknown resource: {name}"))),
    }
}

fn dev_name_to_idx(name: &str) -> PyResult<u8> {
    match name {
        "KNIGHT" => Ok(DEV_KNIGHT as u8),
        "YEAR_OF_PLENTY" => Ok(DEV_YOP as u8),
        "MONOPOLY" => Ok(DEV_MONOPOLY as u8),
        "ROAD_BUILDING" => Ok(DEV_ROAD_BUILDING as u8),
        "VICTORY_POINT" => Ok(DEV_VP as u8),
        _ => Err(PyValueError::new_err(format!("Unknown dev card: {name}"))),
    }
}

fn action_to_py<'py>(py: Python<'py>, a: Action) -> PyResult<Bound<'py, PyTuple>> {
    match a {
        Action::Roll => Ok(("ROLL", py.None()).into_pyobject(py)?),
        Action::EndTurn => Ok(("END_TURN", py.None()).into_pyobject(py)?),
        Action::BuildSettlement(n) => Ok(("BUILD_SETTLEMENT", n).into_pyobject(py)?),
        Action::BuildRoad(eid) => {
            let (u, v) = EDGES[eid as usize];
            Ok(("BUILD_ROAD", (u, v)).into_pyobject(py)?)
        }
        Action::BuildCity(n) => Ok(("BUILD_CITY", n).into_pyobject(py)?),
        Action::BuyDevCard => Ok(("BUY_DEVELOPMENT_CARD", py.None()).into_pyobject(py)?),
        Action::PlayKnight => Ok(("PLAY_KNIGHT_CARD", py.None()).into_pyobject(py)?),
        Action::PlayRoadBuilding => Ok(("PLAY_ROAD_BUILDING", py.None()).into_pyobject(py)?),
        Action::PlayMonopoly(r) => Ok(("PLAY_MONOPOLY", RES_NAMES[r as usize]).into_pyobject(py)?),
        Action::PlayYearOfPlenty(r1, r2) => {
            if r2 == NO_IDX {
                Ok(("PLAY_YEAR_OF_PLENTY", (RES_NAMES[r1 as usize],)).into_pyobject(py)?)
            } else {
                Ok((
                    "PLAY_YEAR_OF_PLENTY",
                    (RES_NAMES[r1 as usize], RES_NAMES[r2 as usize]),
                )
                    .into_pyobject(py)?)
            }
        }
        Action::MaritimeTrade(g, rate, ask) => {
            let mut vals: [Option<&str>; 5] = [None; 5];
            for slot in vals.iter_mut().take(rate as usize) {
                *slot = Some(RES_NAMES[g as usize]);
            }
            vals[4] = Some(RES_NAMES[ask as usize]);
            Ok(("MARITIME_TRADE", (vals[0], vals[1], vals[2], vals[3], vals[4])).into_pyobject(py)?)
        }
        Action::Discard(r) => Ok(("DISCARD_RESOURCE", RES_NAMES[r as usize]).into_pyobject(py)?),
        Action::MoveRobber(tid, victim) => {
            let coord = TILE_COORDS[tid as usize];
            if victim == NO_IDX {
                Ok(("MOVE_ROBBER", (coord, py.None())).into_pyobject(py)?)
            } else {
                Ok(("MOVE_ROBBER", (coord, victim)).into_pyobject(py)?)
            }
        }
    }
}

fn py_to_action(kind: &str, value: &Bound<'_, PyAny>) -> PyResult<Action> {
    match kind {
        "ROLL" => Ok(Action::Roll),
        "END_TURN" => Ok(Action::EndTurn),
        "BUILD_SETTLEMENT" => Ok(Action::BuildSettlement(value.extract::<u8>()?)),
        "BUILD_ROAD" => {
            let (u, v): (u8, u8) = value.extract()?;
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            let eid = find_edge_id(a, b)
                .ok_or_else(|| PyValueError::new_err(format!("Invalid edge ({a}, {b})")))?;
            Ok(Action::BuildRoad(eid))
        }
        "BUILD_CITY" => Ok(Action::BuildCity(value.extract::<u8>()?)),
        "BUY_DEVELOPMENT_CARD" => Ok(Action::BuyDevCard),
        "PLAY_KNIGHT_CARD" => Ok(Action::PlayKnight),
        "PLAY_ROAD_BUILDING" => Ok(Action::PlayRoadBuilding),
        "PLAY_MONOPOLY" => Ok(Action::PlayMonopoly(res_name_to_idx(&value.extract::<String>()?)?)),
        "PLAY_YEAR_OF_PLENTY" => {
            let items: Vec<String> = value.extract()?;
            if items.is_empty() || items.len() > 2 {
                return Err(PyValueError::new_err("Invalid PLAY_YEAR_OF_PLENTY value"));
            }
            let r1 = res_name_to_idx(&items[0])?;
            let r2 = if items.len() == 2 {
                res_name_to_idx(&items[1])?
            } else {
                NO_IDX
            };
            Ok(Action::PlayYearOfPlenty(r1, r2))
        }
        "MARITIME_TRADE" => {
            let items: Vec<Option<String>> = value.extract()?;
            if items.len() != 5 {
                return Err(PyValueError::new_err("MARITIME_TRADE expects 5-tuple"));
            }
            let give_str = items[0]
                .as_deref()
                .ok_or_else(|| PyValueError::new_err("Missing give resource"))?;
            let ask_str = items[4]
                .as_deref()
                .ok_or_else(|| PyValueError::new_err("Missing ask resource"))?;
            let mut rate = 0u8;
            for item in &items[..4] {
                if item.is_some() {
                    rate += 1;
                }
            }
            Ok(Action::MaritimeTrade(
                res_name_to_idx(give_str)?,
                rate,
                res_name_to_idx(ask_str)?,
            ))
        }
        "DISCARD_RESOURCE" => Ok(Action::Discard(res_name_to_idx(&value.extract::<String>()?)?)),
        "MOVE_ROBBER" => {
            let (coord, victim_opt): ((i8, i8, i8), Option<u8>) = value.extract()?;
            let tid = find_tile_id(coord)
                .ok_or_else(|| PyValueError::new_err(format!("Invalid tile coord {coord:?}")))?;
            Ok(Action::MoveRobber(tid, victim_opt.unwrap_or(NO_IDX)))
        }
        _ => Err(PyValueError::new_err(format!("Unsupported action type: {kind}"))),
    }
}

/// Sync a live Python `catanatron.game.Game` directly into a `ColonistState`.
fn sync_from_py_game(py_game: &Bound<'_, PyAny>) -> PyResult<ColonistState> {
    let py_state = py_game.getattr("state")?;
    let py_board = py_state.getattr("board")?;
    let py_map = py_board.getattr("map")?;
    let py_colors = py_state.getattr("colors")?;
    let color0 = py_colors.get_item(0)?;
    let color1 = py_colors.get_item(1)?;

    let mut st = ColonistState::new(1);
    st.vps_to_win = py_game.getattr("vps_to_win")?.extract::<u8>()?;
    st.discard_limit = py_state.getattr("discard_limit")?.extract::<u8>()?;
    st.friendly_robber = py_state.getattr("friendly_robber")?.extract::<bool>()?;
    let dice_mode: String = py_state.getattr("dice_mode")?.extract()?;
    st.balanced_dice_mode = dice_mode == "balanced";

    // 1. Land tiles (resources & numbers).
    let land_tiles = py_map.getattr("land_tiles")?;
    for (tid, &coord) in TILE_COORDS.iter().enumerate() {
        let tile = land_tiles.get_item(coord)?;
        let res_obj = tile.getattr("resource")?;
        if res_obj.is_none() {
            st.tile_resource[tid] = DESERT;
            st.tile_number[tid] = 0;
        } else {
            let rname: String = res_obj.extract()?;
            st.tile_resource[tid] = res_name_to_idx(&rname)?;
            st.tile_number[tid] = tile.getattr("number")?.extract::<u8>()?;
        }
    }

    // 2. Ports.
    st.node_port = [NO_IDX; 54];
    let port_nodes = py_map.getattr("port_nodes")?;
    for item in port_nodes.call_method0("items")?.try_iter()? {
        let pair = item?;
        let pr_obj = pair.get_item(0)?;
        let pr_code = if pr_obj.is_none() {
            PORT_3TO1
        } else {
            res_name_to_idx(&pr_obj.extract::<String>()?)?
        };
        let nodes = pair.get_item(1)?;
        for n in nodes.try_iter()? {
            let nid = n?.extract::<usize>()?;
            if nid < 54 {
                st.node_port[nid] = pr_code;
            }
        }
    }
    for (pi, &(na, _)) in PORT_NODES.iter().enumerate() {
        st.port_resource[pi] = st.node_port[na as usize];
    }

    // 3. Robber tile.
    let rob_coord: (i8, i8, i8) = py_board.getattr("robber_coordinate")?.extract()?;
    st.robber_tile = find_tile_id(rob_coord).unwrap_or(0);

    // 4. Buildings (settlements & cities) and board_buildable.
    st.settlements = [0; 2];
    st.cities = [0; 2];
    st.board_buildable = (1u64 << 54) - 1;
    let buildings = py_board.getattr("buildings")?;
    for item in buildings.call_method0("items")?.try_iter()? {
        let kv = item?;
        let nid: u8 = kv.get_item(0)?.extract()?;
        let val = kv.get_item(1)?;
        let c = val.get_item(0)?;
        let btype: String = val.get_item(1)?.extract()?;
        let pi = if c.eq(&color0)? { 0usize } else { 1usize };
        if btype == "SETTLEMENT" {
            st.settlements[pi] |= 1u64 << nid;
        } else {
            st.cities[pi] |= 1u64 << nid;
        }
        st.board_buildable = crate::state::clear_proximity(st.board_buildable, nid);
    }

    // Last initial settlement per player from buildings_by_color.
    let bbc = py_state.getattr("buildings_by_color")?;
    for (pi, col) in [(0usize, &color0), (1usize, &color1)] {
        let p_dict = bbc.get_item(col)?;
        let setts_list: Vec<u8> = p_dict.get_item("SETTLEMENT")?.extract()?;
        st.last_initial_settlement[pi] = setts_list.last().copied().unwrap_or(NO_IDX);
    }

    // 5. Roads.
    st.roads = [0; 2];
    let py_roads = py_board.getattr("roads")?;
    for item in py_roads.call_method0("items")?.try_iter()? {
        let kv = item?;
        let (u, v): (u8, u8) = kv.get_item(0)?.extract()?;
        let c = kv.get_item(1)?;
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        if let Some(eid) = find_edge_id(a, b) {
            let pi = if c.eq(&color0)? { 0usize } else { 1usize };
            st.roads[pi] |= 1u128 << eid;
        }
    }

    // 6. Player state dictionary.
    let ps = py_state.getattr("player_state")?;
    for pi in 0..2 {
        let prefix = format!("P{pi}");
        for r in 0..5 {
            st.hands[pi][r] = ps.get_item(format!("{prefix}_{}_IN_HAND", RES_NAMES[r]))?.extract()?;
        }
        for d in 0..5 {
            st.devs_in_hand[pi][d] = ps.get_item(format!("{prefix}_{}_IN_HAND", DEV_NAMES[d]))?.extract()?;
        }
        for d in 0..4 {
            st.devs_played[pi][d] = ps.get_item(format!("{prefix}_PLAYED_{}", DEV_NAMES[d]))?.extract()?;
            st.devs_owned_at_start[pi][d] = ps
                .get_item(format!("{prefix}_{}_OWNED_AT_START", DEV_NAMES[d]))?
                .extract()?;
        }
        st.visible_vp[pi] = ps.get_item(format!("{prefix}_VICTORY_POINTS"))?.extract()?;
        st.actual_vp[pi] = ps.get_item(format!("{prefix}_ACTUAL_VICTORY_POINTS"))?.extract()?;
        st.roads_left[pi] = ps.get_item(format!("{prefix}_ROADS_AVAILABLE"))?.extract()?;
        st.setts_left[pi] = ps.get_item(format!("{prefix}_SETTLEMENTS_AVAILABLE"))?.extract()?;
        st.cities_left[pi] = ps.get_item(format!("{prefix}_CITIES_AVAILABLE"))?.extract()?;
        st.road_len[pi] = ps.get_item(format!("{prefix}_LONGEST_ROAD_LENGTH"))?.extract()?;
        st.has_rolled[pi] = ps.get_item(format!("{prefix}_HAS_ROLLED"))?.extract()?;
        st.has_played_dev[pi] = ps
            .get_item(format!("{prefix}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"))?
            .extract()?;
        if ps.get_item(format!("{prefix}_HAS_ROAD"))?.extract::<bool>()? {
            st.longest_road_holder = pi as u8;
            st.longest_road_len = st.road_len[pi];
        }
        if ps.get_item(format!("{prefix}_HAS_ARMY"))?.extract::<bool>()? {
            st.largest_army_holder = pi as u8;
            st.largest_army_len = st.devs_played[pi][DEV_KNIGHT];
        }
    }

    // 7. Bank & dev deck.
    let bank_vec: Vec<u8> = py_state.getattr("resource_freqdeck")?.extract()?;
    for r in 0..5 {
        st.bank[r] = bank_vec[r];
    }
    let dev_list: Vec<String> = py_state.getattr("development_listdeck")?.extract()?;
    st.dev_deck = [0; 25];
    st.dev_deck_len = dev_list.len().min(25) as u8;
    for (i, name) in dev_list.iter().take(25).enumerate() {
        st.dev_deck[i] = dev_name_to_idx(name)?;
    }

    // 8. Turn & prompt state.
    st.current_player = py_state.getattr("current_player_index")?.extract::<u8>()?;
    st.current_turn_player = py_state.getattr("current_turn_index")?.extract::<u8>()?;
    st.is_initial_build = py_state.getattr("is_initial_build_phase")?.extract::<bool>()?;
    st.is_road_building = py_state.getattr("is_road_building")?.extract::<bool>()?;
    st.free_roads_left = py_state.getattr("free_roads_available")?.extract::<u8>()?;
    let dc: Vec<u8> = py_state.getattr("discard_counts")?.extract()?;
    st.discard_counts = [dc[0], dc[1]];
    st.num_turns = py_state.getattr("num_turns")?.extract::<u16>()?;

    let prompt_name: String = py_state.getattr("current_prompt")?.getattr("name")?.extract()?;
    st.prompt = match prompt_name.as_str() {
        "BUILD_INITIAL_SETTLEMENT" => Prompt::BuildInitialSettlement,
        "BUILD_INITIAL_ROAD" => Prompt::BuildInitialRoad,
        "PLAY_TURN" => Prompt::PlayTurn,
        "DISCARD" => Prompt::Discard,
        "MOVE_ROBBER" => Prompt::MoveRobber,
        other => return Err(PyValueError::new_err(format!("Unsupported prompt: {other}"))),
    };

    // 9. Balanced dice controller sync.
    let py_dc = py_state.getattr("dice_controller")?;
    if !py_dc.is_none() {
        let wdeck = py_dc.getattr("weighted_dice_deck")?;
        for i in 0..11 {
            let bucket = wdeck.get_item(i)?;
            let pairs = bucket.getattr("dice_pairs")?;
            st.dice.counts[i] = pairs.len()? as u8;
            st.dice.recent_counts[i] = bucket.getattr("recently_rolled_count")?.extract::<i16>()?;
        }
        st.dice.cards_left = py_dc.getattr("cards_left_in_deck")?.extract::<u8>()?;
        let recent: Vec<u8> = py_dc.getattr("recent_rolls")?.extract()?;
        st.dice.recent_len = recent.len().min(5) as u8;
        let offset = recent.len().saturating_sub(5);
        for (k, &tot) in recent[offset..].iter().enumerate() {
            st.dice.recent_ring[k] = tot.saturating_sub(2).min(10);
        }
        let streak = py_dc.getattr("seven_streak_count")?;
        let sp = streak.get_item("player_color")?;
        st.dice.streak_player = if sp.is_none() {
            NO_IDX
        } else if sp.eq(&color0)? {
            0
        } else {
            1
        };
        st.dice.streak_count = streak.get_item("streak_count")?.extract::<u8>()?;

        let tot_sevens = py_dc.getattr("total_sevens_rolled_by_player")?;
        st.dice.sevens_by_player = [0, 0];
        st.dice.player_seen = [false, false];
        for item in tot_sevens.call_method0("items")?.try_iter()? {
            let kv = item?;
            let c = kv.get_item(0)?;
            let cnt: u16 = kv.get_item(1)?.extract()?;
            let pi = if c.eq(&color0)? { 0usize } else { 1usize };
            st.dice.sevens_by_player[pi] = cnt;
            st.dice.player_seen[pi] = true;
        }
    }

    // 10. Sync public belief strictly using Python's `estimate_opponent_hand_belief`
    //     for both seats (so Rust belief matches Python's hidden-info-safe card counter!).
    st.belief.total_cards = [st.hand_total(0), st.hand_total(1)];
    if let Ok(pb_mod) = py_game.py().import("catanatron.players.public_belief") {
        let est_fn = pb_mod.getattr("estimate_opponent_hand_belief")?;
        for (viewer_idx, viewer_col) in [(0usize, &color0), (1usize, &color1)] {
            let opp_idx = 1 - viewer_idx;
            if let Ok(belief) = est_fn.call1((py_game, viewer_col)) {
                let exp_dict = belief.getattr("expected")?;
                for r in 0..5 {
                    st.belief.expected[opp_idx][r] =
                        exp_dict.get_item(RES_NAMES[r])?.extract::<f32>()?;
                }
                st.belief.is_exact[opp_idx] = belief.getattr("is_exact")?.extract::<bool>()?;
            }
        }
    }

    st.check_winner();
    Ok(st)
}

#[pyclass]
#[derive(Clone)]
pub struct RustGame {
    pub state: ColonistState,
    pub rng: FastRng,
}

#[pymethods]
impl RustGame {
    #[new]
    #[pyo3(signature = (seed=42))]
    pub fn new(seed: u64) -> Self {
        Self {
            state: ColonistState::new(seed),
            rng: FastRng::new(seed.wrapping_mul(6364136223846793005).wrapping_add(1)),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (py_game, seed=42))]
    pub fn from_python_game(py_game: &Bound<'_, PyAny>, seed: u64) -> PyResult<Self> {
        let state = sync_from_py_game(py_game)?;
        Ok(Self {
            state,
            rng: FastRng::new(seed),
        })
    }

    pub fn copy(&self) -> Self {
        self.clone()
    }

    pub fn legal_actions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut acts = Vec::with_capacity(64);
        generate_actions(&self.state, &mut acts);
        let list = PyList::empty(py);
        for a in acts {
            list.append(action_to_py(py, a)?)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (kind, value=None, forced_roll=None, forced_dev=None, forced_rob=None))]
    pub fn step(
        &mut self,
        py: Python<'_>,
        kind: &str,
        value: Option<&Bound<'_, PyAny>>,
        forced_roll: Option<u8>,
        forced_dev: Option<&str>,
        forced_rob: Option<&str>,
    ) -> PyResult<()> {
        let val_any = match value {
            Some(v) => v.clone(),
            None => py.None().into_bound(py),
        };
        let act = py_to_action(kind, &val_any)?;
        let forced = ForcedOutcome {
            roll_total: forced_roll,
            dev_card: match forced_dev {
                Some(s) => Some(dev_name_to_idx(s)?),
                None => None,
            },
            robbed_resource: match forced_rob {
                Some(s) => Some(res_name_to_idx(s)?),
                None => None,
            },
        };
        apply_action_with_outcome(&mut self.state, act, &mut self.rng, forced);
        Ok(())
    }

    #[pyo3(signature = (beam_width=10, max_depth=4))]
    pub fn choose_planner_move<'py>(
        &self,
        py: Python<'py>,
        beam_width: usize,
        max_depth: usize,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let a = choose_planner_action(&self.state, beam_width, max_depth);
        action_to_py(py, a)
    }

    #[pyo3(signature = (
        beam_width=10,
        max_depth=4,
        top_k_midgame=4,
        close_margin=6.0,
        num_rollouts=24,
        max_turns_ahead=12,
        prior_weight=0.25,
        use_beam_in_rollout=false,
        rollout_openings=false,
        opening_rollouts=24,
        rollout_robber=false,
        decision_seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn choose_rollout_move<'py>(
        &self,
        py: Python<'py>,
        beam_width: usize,
        max_depth: usize,
        top_k_midgame: usize,
        close_margin: f32,
        num_rollouts: usize,
        max_turns_ahead: u16,
        prior_weight: f32,
        use_beam_in_rollout: bool,
        rollout_openings: bool,
        opening_rollouts: usize,
        rollout_robber: bool,
        decision_seed: u64,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let cfg = RolloutConfig {
            beam_width,
            max_depth,
            top_k_midgame,
            close_margin,
            num_rollouts,
            max_turns_ahead,
            prior_weight,
            use_beam_in_rollout,
            rollout_openings,
            opening_rollouts,
            rollout_robber,
        };
        let st = self.state;
        let a = py.allow_threads(move || choose_rollout_action(&st, cfg, decision_seed));
        action_to_py(py, a)
    }

    #[pyo3(signature = (params, beam_width=10, max_depth=4))]
    pub fn choose_planner_move_params<'py>(
        &self,
        py: Python<'py>,
        params: Vec<f32>,
        beam_width: usize,
        max_depth: usize,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let lp = LeafParams::from_slice(&params)
            .ok_or_else(|| PyValueError::new_err("Expected 39 LeafParams floats"))?;
        let a = choose_planner_action_params(&self.state, beam_width, max_depth, &lp);
        action_to_py(py, a)
    }

    #[pyo3(signature = (viewer, is_end_of_turn=true))]
    pub fn leaf_value(&self, viewer: usize, is_end_of_turn: bool) -> f32 {
        leaf_value(&self.state, viewer, is_end_of_turn, None)
    }

    #[pyo3(signature = (viewer, num_rollouts=32, max_turns_ahead=12, seed=42, use_beam_rollout=false))]
    pub fn rollout_score(
        &self,
        py: Python<'_>,
        viewer: usize,
        num_rollouts: usize,
        max_turns_ahead: u16,
        seed: u64,
        use_beam_rollout: bool,
    ) -> (f32, f32) {
        let st = self.state;
        py.allow_threads(move || {
            evaluate_belief_rollouts(&st, viewer, num_rollouts, max_turns_ahead, seed, use_beam_rollout)
        })
    }

    pub fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let st = &self.state;
        d.set_item("current_player", st.current_player)?;
        d.set_item("current_turn_player", st.current_turn_player)?;
        d.set_item(
            "prompt",
            match st.prompt {
                Prompt::BuildInitialSettlement => "BUILD_INITIAL_SETTLEMENT",
                Prompt::BuildInitialRoad => "BUILD_INITIAL_ROAD",
                Prompt::PlayTurn => "PLAY_TURN",
                Prompt::Discard => "DISCARD",
                Prompt::MoveRobber => "MOVE_ROBBER",
            },
        )?;
        d.set_item("visible_vp", (st.visible_vp[0], st.visible_vp[1]))?;
        d.set_item("actual_vp", (st.actual_vp[0], st.actual_vp[1]))?;
        d.set_item(
            "hands",
            (
                st.hands[0].iter().map(|&x| x as u16).collect::<Vec<u16>>(),
                st.hands[1].iter().map(|&x| x as u16).collect::<Vec<u16>>(),
            ),
        )?;
        d.set_item("bank", st.bank.iter().map(|&x| x as u16).collect::<Vec<u16>>())?;
        d.set_item("road_len", (st.road_len[0], st.road_len[1]))?;
        d.set_item("longest_road_holder", if st.longest_road_holder == NO_IDX { None } else { Some(st.longest_road_holder) })?;
        d.set_item("largest_army_holder", if st.largest_army_holder == NO_IDX { None } else { Some(st.largest_army_holder) })?;
        d.set_item("robber_coord", TILE_COORDS[st.robber_tile as usize])?;
        d.set_item("num_turns", st.num_turns)?;
        d.set_item("dev_deck_len", st.dev_deck_len)?;
        d.set_item("winner", if st.winner == NO_IDX { None } else { Some(st.winner) })?;
        d.set_item("p7_p0", st.dice.seven_probability(0))?;
        d.set_item("p7_p1", st.dice.seven_probability(1))?;
        Ok(d)
    }

    /// Extract 96 strictly hidden-info-safe NNUE features from viewer `player_idx`.
    #[pyo3(signature = (player_idx, is_end_of_turn=true))]
    pub fn extract_nnue_features(&self, player_idx: usize, is_end_of_turn: bool) -> PyResult<Vec<f32>> {
        if player_idx > 1 {
            return Err(PyValueError::new_err("player_idx must be 0 or 1"));
        }
        Ok(extract_features(&self.state, player_idx, is_end_of_turn, None).to_vec())
    }

    /// Choose action using HybridEval (SPSA params + optional midgame/opening NNUE or ensemble
    /// + optional NNUE discard, public-belief robber, smart tactics, and 2-ply expectimax).
    #[pyo3(signature = (
        params,
        open_params=None,
        mid_nnue=None,
        open_nnue=None,
        spsa_weight=1.0,
        nnue_weight=0.0,
        open_spsa_weight=1.0,
        open_nnue_weight=0.0,
        beam_width=12,
        max_depth=4,
        exp_topk=0,
        exp_margin=4.0,
        exp_blend=0.5,
        use_nnue_discard=false,
        use_belief_robber=false,
        use_smart_tactics=false,
        steal_bonus=1.35,
        preroll_knight_thresh=0.8,
        opening_k_extra=0,
        eval_opening_roads=false,
        opening_roads_p3=false,
        tactical_endturn_fix=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn choose_hybrid_move<'py>(
        &self,
        py: Python<'py>,
        params: Vec<f32>,
        open_params: Option<Vec<f32>>,
        mid_nnue: Option<&Bound<'_, PyAny>>,
        open_nnue: Option<&Bound<'_, PyAny>>,
        spsa_weight: f32,
        nnue_weight: f32,
        open_spsa_weight: f32,
        open_nnue_weight: f32,
        beam_width: usize,
        max_depth: usize,
        exp_topk: usize,
        exp_margin: f32,
        exp_blend: f32,
        use_nnue_discard: bool,
        use_belief_robber: bool,
        use_smart_tactics: bool,
        steal_bonus: f32,
        preroll_knight_thresh: f32,
        opening_k_extra: usize,
        eval_opening_roads: bool,
        opening_roads_p3: bool,
        tactical_endturn_fix: bool,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let lp = LeafParams::from_slice(&params)
            .ok_or_else(|| PyValueError::new_err("Expected 39 params floats"))?;
        let op = match open_params {
            Some(v) => LeafParams::from_slice(&v)
                .ok_or_else(|| PyValueError::new_err("Expected 39 open_params floats"))?,
            None => lp,
        };
        let mid_ens = mid_nnue.and_then(|o| o.extract::<PyRef<'_, RustNnueEnsemble>>().ok());
        let open_ens = open_nnue.and_then(|o| o.extract::<PyRef<'_, RustNnueEnsemble>>().ok());
        let mid_vec = if mid_ens.is_some() {
            Vec::new()
        } else {
            extract_nnue_list(mid_nnue)?
        };
        let open_vec = if open_ens.is_some() {
            Vec::new()
        } else {
            extract_nnue_list(open_nnue)?
        };
        let eval = HybridEval {
            params: &lp,
            open_params: &op,
            mid_nnues: match &mid_ens {
                Some(e) => &e.nets,
                None => &mid_vec,
            },
            open_nnues: match &open_ens {
                Some(e) => &e.nets,
                None => &open_vec,
            },
            spsa_weight,
            nnue_weight,
            open_spsa_weight,
            open_nnue_weight,
            use_nnue_discard,
            use_belief_robber,
            use_smart_tactics,
            steal_bonus,
            preroll_knight_thresh,
            opening_k_extra,
            eval_opening_roads,
            opening_roads_p3,
            tactical_endturn_fix,
        };
        let a = if exp_topk > 1 {
            choose_hybrid_expectimax_action(
                &self.state,
                beam_width,
                max_depth,
                &eval,
                exp_topk,
                exp_margin,
                4,
                2,
                exp_blend,
            )
        } else {
            choose_hybrid_action(&self.state, beam_width, max_depth, &eval)
        };
        action_to_py(py, a)
    }
}

fn extract_nnue_list(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<NnueNet>> {
    let Some(any) = obj else {
        return Ok(Vec::new());
    };
    if any.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(ens) = any.extract::<PyRef<'_, RustNnueEnsemble>>() {
        return Ok(ens.nets.clone());
    }
    if let Ok(single) = any.extract::<PyRef<'_, RustNnue>>() {
        return Ok(vec![single.inner.clone()]);
    }
    if let Ok(list) = any.downcast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            let r: PyRef<'_, RustNnue> = item.extract()?;
            out.push(r.inner.clone());
        }
        return Ok(out);
    }
    Err(PyValueError::new_err("Expected None, RustNnue, or list[RustNnue]"))
}

/// Fast Rust-native f32 NNUE MLP (96 or 132 -> h1 -> h2 -> 1 + optional linear skip).
#[pyclass]
#[derive(Clone)]
pub struct RustNnue {
    pub inner: NnueNet,
}

#[pymethods]
impl RustNnue {
    #[new]
    #[pyo3(signature = (h1, h2, w1, b1, w2, b2, w3, b3, w_skip=None, activation=0, b3_phases=None))]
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
        w_skip: Option<Vec<f32>>,
        activation: u8,
        b3_phases: Option<Vec<f32>>,
    ) -> PyResult<Self> {
        let inner = NnueNet::new(
            h1,
            h2,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
            w_skip.unwrap_or_default(),
            activation,
            b3_phases,
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    pub fn eval_features(&self, feats: Vec<f32>) -> PyResult<f32> {
        if feats.len() < self.inner.in_dim {
            return Err(PyValueError::new_err(format!(
                "Expected at least {} features, got {}",
                self.inner.in_dim,
                feats.len()
            )));
        }
        Ok(self.inner.eval_logit(&feats))
    }

    #[getter]
    pub fn num_features(&self) -> usize {
        self.inner.in_dim
    }

    #[getter]
    pub fn activation(&self) -> u8 {
        self.inner.activation
    }

    #[getter]
    pub fn num_heads(&self) -> usize {
        self.inner.num_heads
    }
}

/// Zero-copy ensemble of `RustNnue` models (avoids per-decision cloning from Python).
#[pyclass]
#[derive(Clone)]
pub struct RustNnueEnsemble {
    pub nets: Vec<NnueNet>,
}

#[pymethods]
impl RustNnueEnsemble {
    #[new]
    pub fn new(models: Vec<PyRef<'_, RustNnue>>) -> Self {
        Self {
            nets: models.into_iter().map(|m| m.inner.clone()).collect(),
        }
    }

    #[getter]
    pub fn size(&self) -> usize {
        self.nets.len()
    }
}

/// Parallel `rayon` benchmark of full Rust `ColonistPlanner` (`P vs P`) games (GIL released).
#[pyfunction]
#[pyo3(signature = (num_games=200, seed=42, beam_width=10, max_depth=4))]
pub fn benchmark_p_vs_p<'py>(
    py: Python<'py>,
    num_games: usize,
    seed: u64,
    beam_width: usize,
    max_depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (w0, w1, trunc, turns_sum, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let results: Vec<(u8, u8, u8, u16)> = (0..num_games)
            .into_par_iter()
            .map(|i| play_planner_game(seed + (i as u64) * 97, beam_width, max_depth))
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let mut w0 = 0usize;
        let mut w1 = 0usize;
        let mut trunc = 0usize;
        let mut turns = 0u64;
        for (w, _, _, t) in results {
            if w == 0 {
                w0 += 1;
            } else if w == 1 {
                w1 += 1;
            } else {
                trunc += 1;
            }
            turns += t as u64;
        }
        (w0, w1, trunc, turns, dt)
    });

    let d = PyDict::new(py);
    d.set_item("games", num_games)?;
    d.set_item("seat0_wins", w0)?;
    d.set_item("seat1_wins", w1)?;
    d.set_item("truncated", trunc)?;
    d.set_item("mean_turns", (turns_sum as f64) / (num_games.max(1) as f64))?;
    d.set_item("elapsed_sec", elapsed)?;
    d.set_item("games_per_sec", (num_games as f64) / elapsed.max(1e-9))?;
    Ok(d)
}

/// Parallel `rayon` benchmark of fast rollout policy (`fast vs fast`) games (GIL released).
#[pyfunction]
#[pyo3(signature = (num_games=1000, seed=42))]
pub fn benchmark_fast_rollouts<'py>(
    py: Python<'py>,
    num_games: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let (w0, w1, trunc, turns_sum, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let results: Vec<(u8, u16)> = (0..num_games)
            .into_par_iter()
            .map(|i| {
                let s = seed + (i as u64) * 97;
                let mut st = ColonistState::new(s);
                let mut rng = FastRng::new(s.wrapping_mul(6364136223846793005).wrapping_add(1));
                let mut ticks = 0u32;
                while st.winner == NO_IDX && ticks < 2500 {
                    let a = choose_fast_rollout_action(&st);
                    apply_action(&mut st, a, &mut rng);
                    ticks += 1;
                }
                (st.winner, st.num_turns)
            })
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let mut w0 = 0usize;
        let mut w1 = 0usize;
        let mut trunc = 0usize;
        let mut turns = 0u64;
        for (w, t) in results {
            if w == 0 {
                w0 += 1;
            } else if w == 1 {
                w1 += 1;
            } else {
                trunc += 1;
            }
            turns += t as u64;
        }
        (w0, w1, trunc, turns, dt)
    });

    let d = PyDict::new(py);
    d.set_item("games", num_games)?;
    d.set_item("seat0_wins", w0)?;
    d.set_item("seat1_wins", w1)?;
    d.set_item("truncated", trunc)?;
    d.set_item("mean_turns", (turns_sum as f64) / (num_games.max(1) as f64))?;
    d.set_item("elapsed_sec", elapsed)?;
    d.set_item("games_per_sec", (num_games as f64) / elapsed.max(1e-9))?;
    Ok(d)
}

/// Evaluate a batch of Python candidate `Game` states in parallel using strictly hidden-info-safe
/// Rust belief-sampled multi-turn rollouts! Returns list of `(win_prob, mean_score)`.
#[pyfunction]
#[pyo3(signature = (py_games, viewer, num_rollouts=24, max_turns_ahead=10, seed=42, use_beam_rollout=false))]
pub fn evaluate_py_candidates_rollouts(
    py: Python<'_>,
    py_games: Vec<Bound<'_, PyAny>>,
    viewer: usize,
    num_rollouts: usize,
    max_turns_ahead: u16,
    seed: u64,
    use_beam_rollout: bool,
) -> PyResult<Vec<(f32, f32)>> {
    let states: Vec<ColonistState> = py_games
        .iter()
        .map(|g| sync_from_py_game(g))
        .collect::<PyResult<Vec<_>>>()?;

    let out = py.allow_threads(move || {
        states
            .par_iter()
            .enumerate()
            .map(|(idx, st)| {
                evaluate_belief_rollouts(
                    st,
                    viewer,
                    num_rollouts,
                    max_turns_ahead,
                    seed.wrapping_add((idx as u64) * 1009),
                    use_beam_rollout,
                )
            })
            .collect()
    });
    Ok(out)
}

/// Parallel `rayon` mirrored head-to-head benchmark of Stage-1 CRN Rollout Planner vs Rust `P`!
#[pyfunction]
#[pyo3(signature = (
    num_pairs=100,
    seed=42,
    top_k_midgame=4,
    close_margin=6.0,
    num_rollouts=24,
    max_turns_ahead=12,
    prior_weight=0.25,
    use_beam_in_rollout=false,
    rollout_openings=false,
    opening_rollouts=24,
    rollout_robber=false
))]
#[allow(clippy::too_many_arguments)]
pub fn benchmark_rollout_vs_p<'py>(
    py: Python<'py>,
    num_pairs: usize,
    seed: u64,
    top_k_midgame: usize,
    close_margin: f32,
    num_rollouts: usize,
    max_turns_ahead: u16,
    prior_weight: f32,
    use_beam_in_rollout: bool,
    rollout_openings: bool,
    opening_rollouts: usize,
    rollout_robber: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = RolloutConfig {
        beam_width: 10,
        max_depth: 4,
        top_k_midgame,
        close_margin,
        num_rollouts,
        max_turns_ahead,
        prior_weight,
        use_beam_in_rollout,
        rollout_openings,
        opening_rollouts,
        rollout_robber,
    };

    let (w0, w1, pw, ps, pl, vp_sum, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let res: Vec<(u8, u8, i32, i32)> = (0..num_pairs)
            .into_par_iter()
            .map(|i| play_rollout_vs_p_pair(seed + (i as u64) * 97, cfg))
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let mut w0 = 0usize;
        let mut w1 = 0usize;
        let mut pw = 0usize;
        let mut ps = 0usize;
        let mut pl = 0usize;
        let mut vp = 0i64;
        for (a, b, v0, v1) in res {
            w0 += a as usize;
            w1 += b as usize;
            match a + b {
                2 => pw += 1,
                1 => ps += 1,
                _ => pl += 1,
            }
            vp += (v0 + v1) as i64;
        }
        (w0, w1, pw, ps, pl, vp, dt)
    });

    let games = 2 * num_pairs;
    let wins = w0 + w1;
    let d = PyDict::new(py);
    d.set_item("games", games)?;
    d.set_item("wins", wins)?;
    d.set_item("win_rate", (wins as f64) / (games.max(1) as f64))?;
    d.set_item("seat0_rate", (w0 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("seat1_rate", (w1 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("vp_diff", (vp_sum as f64) / (games.max(1) as f64))?;
    d.set_item("pairs_w", pw)?;
    d.set_item("pairs_s", ps)?;
    d.set_item("pairs_l", pl)?;
    d.set_item("elapsed_sec", elapsed)?;
    Ok(d)
}

/// Parallel `rayon` mirrored benchmark of Exact 11-Dice 2-Ply Expectimax vs Rust `P`.
#[pyfunction]
#[pyo3(signature = (
    num_pairs=150,
    seed=2001,
    top_k=5,
    close_margin=6.0,
    opp_beam=5,
    opp_depth=2,
    blend_expectimax=0.5
))]
pub fn benchmark_expectimax_vs_p<'py>(
    py: Python<'py>,
    num_pairs: usize,
    seed: u64,
    top_k: usize,
    close_margin: f32,
    opp_beam: usize,
    opp_depth: usize,
    blend_expectimax: f32,
) -> PyResult<Bound<'py, PyDict>> {
    let (w0, w1, pw, ps, pl, vp_sum, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let res: Vec<(u8, u8, i32, i32)> = (0..num_pairs)
            .into_par_iter()
            .map(|i| {
                play_expectimax_vs_p_pair(
                    seed + (i as u64) * 97,
                    top_k,
                    close_margin,
                    opp_beam,
                    opp_depth,
                    blend_expectimax,
                )
            })
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let mut w0 = 0usize;
        let mut w1 = 0usize;
        let mut pw = 0usize;
        let mut ps = 0usize;
        let mut pl = 0usize;
        let mut vp = 0i64;
        for (a, b, v0, v1) in res {
            w0 += a as usize;
            w1 += b as usize;
            match a + b {
                2 => pw += 1,
                1 => ps += 1,
                _ => pl += 1,
            }
            vp += (v0 + v1) as i64;
        }
        (w0, w1, pw, ps, pl, vp, dt)
    });

    let games = 2 * num_pairs;
    let wins = w0 + w1;
    let d = PyDict::new(py);
    d.set_item("games", games)?;
    d.set_item("wins", wins)?;
    d.set_item("win_rate", (wins as f64) / (games.max(1) as f64))?;
    d.set_item("seat0_rate", (w0 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("seat1_rate", (w1 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("vp_diff", (vp_sum as f64) / (games.max(1) as f64))?;
    d.set_item("pairs_w", pw)?;
    d.set_item("pairs_s", ps)?;
    d.set_item("pairs_l", pl)?;
    d.set_item("elapsed_sec", elapsed)?;
    Ok(d)
}

#[pyfunction]
pub fn default_leaf_params() -> Vec<f32> {
    LeafParams::default().to_vec()
}

/// Parallel `rayon` mirrored head-to-head evaluation of `cand_params` vs `opp_params`!
#[pyfunction]
#[pyo3(signature = (cand_params, opp_params, num_pairs=400, seed=5001, beam_width=10, max_depth=4))]
pub fn eval_params_vs_params<'py>(
    py: Python<'py>,
    cand_params: Vec<f32>,
    opp_params: Vec<f32>,
    num_pairs: usize,
    seed: u64,
    beam_width: usize,
    max_depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let cp = LeafParams::from_slice(&cand_params)
        .ok_or_else(|| PyValueError::new_err("Expected 39 cand_params floats"))?;
    let op = LeafParams::from_slice(&opp_params)
        .ok_or_else(|| PyValueError::new_err("Expected 39 opp_params floats"))?;

    let (w0, w1, pw, ps, pl, vp_sum, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let res: Vec<(u8, u8, i32, i32)> = (0..num_pairs)
            .into_par_iter()
            .map(|i| play_params_vs_params_pair(seed + (i as u64) * 97, &cp, &op, beam_width, max_depth))
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let mut w0 = 0usize;
        let mut w1 = 0usize;
        let mut pw = 0usize;
        let mut ps = 0usize;
        let mut pl = 0usize;
        let mut vp = 0i64;
        for (a, b, v0, v1) in res {
            w0 += a as usize;
            w1 += b as usize;
            match a + b {
                2 => pw += 1,
                1 => ps += 1,
                _ => pl += 1,
            }
            vp += (v0 + v1) as i64;
        }
        (w0, w1, pw, ps, pl, vp, dt)
    });

    let games = 2 * num_pairs;
    let wins = w0 + w1;
    let d = PyDict::new(py);
    d.set_item("games", games)?;
    d.set_item("wins", wins)?;
    d.set_item("win_rate", (wins as f64) / (games.max(1) as f64))?;
    d.set_item("seat0_rate", (w0 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("seat1_rate", (w1 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("vp_diff", (vp_sum as f64) / (games.max(1) as f64))?;
    d.set_item("pairs_w", pw)?;
    d.set_item("pairs_s", ps)?;
    d.set_item("pairs_l", pl)?;
    d.set_item("elapsed_sec", elapsed)?;
    Ok(d)
}

/// Parallel `rayon` mirrored head-to-head evaluation with SEPARATE opening and midgame params!
#[pyfunction]
#[pyo3(signature = (cand_open, cand_mid, opp_open, opp_mid, num_pairs=400, seed=5001, beam_width=10, max_depth=4))]
#[allow(clippy::too_many_arguments)]
pub fn eval_split_params<'py>(
    py: Python<'py>,
    cand_open: Vec<f32>,
    cand_mid: Vec<f32>,
    opp_open: Vec<f32>,
    opp_mid: Vec<f32>,
    num_pairs: usize,
    seed: u64,
    beam_width: usize,
    max_depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let co = LeafParams::from_slice(&cand_open)
        .ok_or_else(|| PyValueError::new_err("Expected 39 cand_open floats"))?;
    let cm = LeafParams::from_slice(&cand_mid)
        .ok_or_else(|| PyValueError::new_err("Expected 39 cand_mid floats"))?;
    let oo = LeafParams::from_slice(&opp_open)
        .ok_or_else(|| PyValueError::new_err("Expected 39 opp_open floats"))?;
    let om = LeafParams::from_slice(&opp_mid)
        .ok_or_else(|| PyValueError::new_err("Expected 39 opp_mid floats"))?;

    let (w0, w1, pw, ps, pl, vp_sum, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let res: Vec<(u8, u8, i32, i32)> = (0..num_pairs)
            .into_par_iter()
            .map(|i| {
                play_split_params_pair(
                    seed + (i as u64) * 97,
                    &co,
                    &cm,
                    &oo,
                    &om,
                    beam_width,
                    max_depth,
                )
            })
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let mut w0 = 0usize;
        let mut w1 = 0usize;
        let mut pw = 0usize;
        let mut ps = 0usize;
        let mut pl = 0usize;
        let mut vp = 0i64;
        for (a, b, v0, v1) in res {
            w0 += a as usize;
            w1 += b as usize;
            match a + b {
                2 => pw += 1,
                1 => ps += 1,
                _ => pl += 1,
            }
            vp += (v0 + v1) as i64;
        }
        (w0, w1, pw, ps, pl, vp, dt)
    });

    let games = 2 * num_pairs;
    let wins = w0 + w1;
    let d = PyDict::new(py);
    d.set_item("games", games)?;
    d.set_item("wins", wins)?;
    d.set_item("win_rate", (wins as f64) / (games.max(1) as f64))?;
    d.set_item("seat0_rate", (w0 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("seat1_rate", (w1 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("vp_diff", (vp_sum as f64) / (games.max(1) as f64))?;
    d.set_item("pairs_w", pw)?;
    d.set_item("pairs_s", ps)?;
    d.set_item("pairs_l", pl)?;
    d.set_item("elapsed_sec", elapsed)?;
    Ok(d)
}

fn slice_to_le_bytes_f32(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn slice_to_le_bytes_u32(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn slice_to_le_bytes_u16(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Parallel `rayon` self-play data collector returning raw little-endian binary buffers for NumPy.
#[pyfunction]
#[pyo3(signature = (
    params,
    open_params=None,
    mid_nnue=None,
    open_nnue=None,
    spsa_weight=1.0,
    nnue_weight=0.0,
    open_spsa_weight=1.0,
    open_nnue_weight=0.0,
    num_games=20000,
    seed=100001,
    beam_width=10,
    max_depth=4,
    open_eps=0.25,
    mid_eps=0.10,
    samples_per_game=10,
    use_nnue_discard=false,
    use_belief_robber=false,
    use_smart_tactics=false,
    steal_bonus=1.35,
    preroll_knight_thresh=0.8,
    opening_k_extra=0,
    eval_opening_roads=false,
    opening_roads_p3=false,
    tactical_endturn_fix=false,
))]
#[allow(clippy::too_many_arguments)]
pub fn collect_selfplay_data<'py>(
    py: Python<'py>,
    params: Vec<f32>,
    open_params: Option<Vec<f32>>,
    mid_nnue: Option<&Bound<'_, PyAny>>,
    open_nnue: Option<&Bound<'_, PyAny>>,
    spsa_weight: f32,
    nnue_weight: f32,
    open_spsa_weight: f32,
    open_nnue_weight: f32,
    num_games: usize,
    seed: u64,
    beam_width: usize,
    max_depth: usize,
    open_eps: f32,
    mid_eps: f32,
    samples_per_game: usize,
    use_nnue_discard: bool,
    use_belief_robber: bool,
    use_smart_tactics: bool,
    steal_bonus: f32,
    preroll_knight_thresh: f32,
    opening_k_extra: usize,
    eval_opening_roads: bool,
    opening_roads_p3: bool,
    tactical_endturn_fix: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let lp = LeafParams::from_slice(&params)
        .ok_or_else(|| PyValueError::new_err("Expected 39 params floats"))?;
    let op = match open_params {
        Some(v) => LeafParams::from_slice(&v)
            .ok_or_else(|| PyValueError::new_err("Expected 39 open_params floats"))?,
        None => lp,
    };
    let mid_vec = extract_nnue_list(mid_nnue)?;
    let open_vec = extract_nnue_list(open_nnue)?;

    let (feats, yw, yvd, vs, yaux, gids, turns, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let eval = HybridEval {
            params: &lp,
            open_params: &op,
            mid_nnues: &mid_vec,
            open_nnues: &open_vec,
            spsa_weight,
            nnue_weight,
            open_spsa_weight,
            open_nnue_weight,
            use_nnue_discard,
            use_belief_robber,
            use_smart_tactics,
            steal_bonus,
            preroll_knight_thresh,
            opening_k_extra,
            eval_opening_roads,
            opening_roads_p3,
            tactical_endturn_fix,
        };
        let chunks: Vec<_> = (0..num_games)
            .into_par_iter()
            .map(|i| {
                collect_one_selfplay_game(
                    seed + (i as u64) * 131,
                    i as u32,
                    &eval,
                    beam_width,
                    max_depth,
                    open_eps,
                    mid_eps,
                    samples_per_game,
                )
            })
            .collect();
        let total_rows: usize = chunks.iter().map(|c| c.y_win.len()).sum();
        let mut feats = Vec::with_capacity(total_rows * NNUE_FEATURES);
        let mut yw = Vec::with_capacity(total_rows);
        let mut yvd = Vec::with_capacity(total_rows);
        let mut vs = Vec::with_capacity(total_rows);
        let mut yaux = Vec::with_capacity(total_rows * 4);
        let mut gids = Vec::with_capacity(total_rows);
        let mut turns = Vec::with_capacity(total_rows);
        for c in chunks {
            feats.extend_from_slice(&c.features);
            yw.extend_from_slice(&c.y_win);
            yvd.extend_from_slice(&c.y_vp_diff);
            vs.extend_from_slice(&c.v_search);
            yaux.extend_from_slice(&c.y_aux);
            gids.extend_from_slice(&c.game_ids);
            turns.extend_from_slice(&c.turns);
        }
        (feats, yw, yvd, vs, yaux, gids, turns, t0.elapsed().as_secs_f64())
    });

    let d = PyDict::new(py);
    d.set_item("num_rows", yw.len())?;
    d.set_item("num_features", NNUE_FEATURES)?;
    d.set_item("features_bytes", PyBytes::new(py, &slice_to_le_bytes_f32(&feats)))?;
    d.set_item("y_win_bytes", PyBytes::new(py, &slice_to_le_bytes_f32(&yw)))?;
    d.set_item("y_vp_diff_bytes", PyBytes::new(py, &slice_to_le_bytes_f32(&yvd)))?;
    d.set_item("v_search_bytes", PyBytes::new(py, &slice_to_le_bytes_f32(&vs)))?;
    d.set_item("y_aux_bytes", PyBytes::new(py, &slice_to_le_bytes_f32(&yaux)))?;
    d.set_item("game_ids_bytes", PyBytes::new(py, &slice_to_le_bytes_u32(&gids)))?;
    d.set_item("turns_bytes", PyBytes::new(py, &slice_to_le_bytes_u16(&turns)))?;
    d.set_item("elapsed_sec", elapsed)?;
    Ok(d)
}

/// Parallel `rayon` RCT/mixed-on-policy opening data collector.
#[pyfunction]
#[pyo3(signature = (
    params,
    open_params=None,
    mid_nnue=None,
    spsa_weight=1.0,
    nnue_weight=0.0,
    num_games=40000,
    seed=200001,
    beam_width=10,
    max_depth=4,
    top_k_open=8,
    use_nnue_discard=false,
    use_belief_robber=false,
    open_nnue=None,
    open_spsa_weight=1.0,
    open_nnue_weight=0.0,
    onpolicy_prob=0.0,
    use_smart_tactics=false,
    steal_bonus=1.35,
    preroll_knight_thresh=0.8,
    opening_k_extra=0,
    eval_opening_roads=false,
    opening_roads_p3=false,
    tactical_endturn_fix=false,
))]
#[allow(clippy::too_many_arguments)]
pub fn collect_opening_rct_data<'py>(
    py: Python<'py>,
    params: Vec<f32>,
    open_params: Option<Vec<f32>>,
    mid_nnue: Option<&Bound<'_, PyAny>>,
    spsa_weight: f32,
    nnue_weight: f32,
    num_games: usize,
    seed: u64,
    beam_width: usize,
    max_depth: usize,
    top_k_open: usize,
    use_nnue_discard: bool,
    use_belief_robber: bool,
    open_nnue: Option<&Bound<'_, PyAny>>,
    open_spsa_weight: f32,
    open_nnue_weight: f32,
    onpolicy_prob: f32,
    use_smart_tactics: bool,
    steal_bonus: f32,
    preroll_knight_thresh: f32,
    opening_k_extra: usize,
    eval_opening_roads: bool,
    opening_roads_p3: bool,
    tactical_endturn_fix: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let lp = LeafParams::from_slice(&params)
        .ok_or_else(|| PyValueError::new_err("Expected 39 params floats"))?;
    let op = match open_params {
        Some(v) => LeafParams::from_slice(&v)
            .ok_or_else(|| PyValueError::new_err("Expected 39 open_params floats"))?,
        None => lp,
    };
    let mid_vec = extract_nnue_list(mid_nnue)?;
    let open_vec = extract_nnue_list(open_nnue)?;

    let (feats, yw, yvd, gids, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let eval = HybridEval {
            params: &lp,
            open_params: &op,
            mid_nnues: &mid_vec,
            open_nnues: &open_vec,
            spsa_weight,
            nnue_weight,
            open_spsa_weight,
            open_nnue_weight,
            use_nnue_discard,
            use_belief_robber,
            use_smart_tactics,
            steal_bonus,
            preroll_knight_thresh,
            opening_k_extra,
            eval_opening_roads,
            opening_roads_p3,
            tactical_endturn_fix,
        };
        let chunks: Vec<_> = (0..num_games)
            .into_par_iter()
            .map(|i| {
                collect_one_opening_rct_game(
                    seed + (i as u64) * 137,
                    i as u32,
                    &eval,
                    beam_width,
                    max_depth,
                    top_k_open,
                    onpolicy_prob,
                )
            })
            .collect();
        let total_rows: usize = chunks.iter().map(|c| c.y_win.len()).sum();
        let mut feats = Vec::with_capacity(total_rows * NNUE_FEATURES);
        let mut yw = Vec::with_capacity(total_rows);
        let mut yvd = Vec::with_capacity(total_rows);
        let mut gids = Vec::with_capacity(total_rows);
        for c in chunks {
            feats.extend_from_slice(&c.features);
            yw.extend_from_slice(&c.y_win);
            yvd.extend_from_slice(&c.y_vp_diff);
            gids.extend_from_slice(&c.game_ids);
        }
        (feats, yw, yvd, gids, t0.elapsed().as_secs_f64())
    });

    let d = PyDict::new(py);
    d.set_item("num_rows", yw.len())?;
    d.set_item("num_features", NNUE_FEATURES)?;
    d.set_item("features_bytes", PyBytes::new(py, &slice_to_le_bytes_f32(&feats)))?;
    d.set_item("y_win_bytes", PyBytes::new(py, &slice_to_le_bytes_f32(&yw)))?;
    d.set_item("y_vp_diff_bytes", PyBytes::new(py, &slice_to_le_bytes_f32(&yvd)))?;
    d.set_item("game_ids_bytes", PyBytes::new(py, &slice_to_le_bytes_u32(&gids)))?;
    d.set_item("elapsed_sec", elapsed)?;
    Ok(d)
}

/// Parallel `rayon` mirrored match comparing Candidate HybridEval vs Opponent HybridEval.
#[pyfunction]
#[pyo3(signature = (
    cand_params,
    opp_params,
    cand_open_params=None,
    opp_open_params=None,
    cand_mid_nnue=None,
    cand_open_nnue=None,
    opp_mid_nnue=None,
    opp_open_nnue=None,
    cand_spsa_w=1.0,
    cand_nnue_w=0.0,
    cand_open_spsa_w=1.0,
    cand_open_nnue_w=0.0,
    opp_spsa_w=1.0,
    opp_nnue_w=0.0,
    opp_open_spsa_w=1.0,
    opp_open_nnue_w=0.0,
    num_pairs=1000,
    seed=300001,
    beam_width=10,
    max_depth=4,
    cand_exp_topk=0,
    cand_exp_margin=4.0,
    cand_exp_blend=0.5,
    cand_nnue_discard=false,
    cand_belief_robber=false,
    opp_nnue_discard=false,
    opp_belief_robber=false,
    cand_beam_width=None,
    cand_max_depth=None,
    opp_beam_width=None,
    opp_max_depth=None,
    cand_smart_tactics=false,
    opp_smart_tactics=false,
    cand_steal_bonus=1.35,
    opp_steal_bonus=1.35,
    cand_preroll_knight_thresh=0.8,
    opp_preroll_knight_thresh=0.8,
    cand_opening_k_extra=0,
    opp_opening_k_extra=0,
    cand_eval_opening_roads=false,
    opp_eval_opening_roads=false,
    cand_opening_roads_p3=false,
    opp_opening_roads_p3=false,
    cand_tactical_endturn_fix=false,
    opp_tactical_endturn_fix=false,
))]
#[allow(clippy::too_many_arguments)]
pub fn eval_hybrid_vs_hybrid<'py>(
    py: Python<'py>,
    cand_params: Vec<f32>,
    opp_params: Vec<f32>,
    cand_open_params: Option<Vec<f32>>,
    opp_open_params: Option<Vec<f32>>,
    cand_mid_nnue: Option<&Bound<'_, PyAny>>,
    cand_open_nnue: Option<&Bound<'_, PyAny>>,
    opp_mid_nnue: Option<&Bound<'_, PyAny>>,
    opp_open_nnue: Option<&Bound<'_, PyAny>>,
    cand_spsa_w: f32,
    cand_nnue_w: f32,
    cand_open_spsa_w: f32,
    cand_open_nnue_w: f32,
    opp_spsa_w: f32,
    opp_nnue_w: f32,
    opp_open_spsa_w: f32,
    opp_open_nnue_w: f32,
    num_pairs: usize,
    seed: u64,
    beam_width: usize,
    max_depth: usize,
    cand_exp_topk: usize,
    cand_exp_margin: f32,
    cand_exp_blend: f32,
    cand_nnue_discard: bool,
    cand_belief_robber: bool,
    opp_nnue_discard: bool,
    opp_belief_robber: bool,
    cand_beam_width: Option<usize>,
    cand_max_depth: Option<usize>,
    opp_beam_width: Option<usize>,
    opp_max_depth: Option<usize>,
    cand_smart_tactics: bool,
    opp_smart_tactics: bool,
    cand_steal_bonus: f32,
    opp_steal_bonus: f32,
    cand_preroll_knight_thresh: f32,
    opp_preroll_knight_thresh: f32,
    cand_opening_k_extra: usize,
    opp_opening_k_extra: usize,
    cand_eval_opening_roads: bool,
    opp_eval_opening_roads: bool,
    cand_opening_roads_p3: bool,
    opp_opening_roads_p3: bool,
    cand_tactical_endturn_fix: bool,
    opp_tactical_endturn_fix: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let cp = LeafParams::from_slice(&cand_params)
        .ok_or_else(|| PyValueError::new_err("Expected 39 cand_params floats"))?;
    let op = LeafParams::from_slice(&opp_params)
        .ok_or_else(|| PyValueError::new_err("Expected 39 opp_params floats"))?;
    let cop = match cand_open_params {
        Some(v) => LeafParams::from_slice(&v)
            .ok_or_else(|| PyValueError::new_err("Expected 39 cand_open_params floats"))?,
        None => cp,
    };
    let oop = match opp_open_params {
        Some(v) => LeafParams::from_slice(&v)
            .ok_or_else(|| PyValueError::new_err("Expected 39 opp_open_params floats"))?,
        None => op,
    };
    let c_mid = extract_nnue_list(cand_mid_nnue)?;
    let c_open = extract_nnue_list(cand_open_nnue)?;
    let o_mid = extract_nnue_list(opp_mid_nnue)?;
    let o_open = extract_nnue_list(opp_open_nnue)?;
    let cbw = cand_beam_width.unwrap_or(beam_width);
    let cmd = cand_max_depth.unwrap_or(max_depth);
    let obw = opp_beam_width.unwrap_or(beam_width);
    let omd = opp_max_depth.unwrap_or(max_depth);

    let (w0, w1, pw, ps, pl, vp_sum, elapsed) = py.allow_threads(move || {
        let t0 = Instant::now();
        let cand = HybridEval {
            params: &cp,
            open_params: &cop,
            mid_nnues: &c_mid,
            open_nnues: &c_open,
            spsa_weight: cand_spsa_w,
            nnue_weight: cand_nnue_w,
            open_spsa_weight: cand_open_spsa_w,
            open_nnue_weight: cand_open_nnue_w,
            use_nnue_discard: cand_nnue_discard,
            use_belief_robber: cand_belief_robber,
            use_smart_tactics: cand_smart_tactics,
            steal_bonus: cand_steal_bonus,
            preroll_knight_thresh: cand_preroll_knight_thresh,
            opening_k_extra: cand_opening_k_extra,
            eval_opening_roads: cand_eval_opening_roads,
            opening_roads_p3: cand_opening_roads_p3,
            tactical_endturn_fix: cand_tactical_endturn_fix,
        };
        let opp = HybridEval {
            params: &op,
            open_params: &oop,
            mid_nnues: &o_mid,
            open_nnues: &o_open,
            spsa_weight: opp_spsa_w,
            nnue_weight: opp_nnue_w,
            open_spsa_weight: opp_open_spsa_w,
            open_nnue_weight: opp_open_nnue_w,
            use_nnue_discard: opp_nnue_discard,
            use_belief_robber: opp_belief_robber,
            use_smart_tactics: opp_smart_tactics,
            steal_bonus: opp_steal_bonus,
            preroll_knight_thresh: opp_preroll_knight_thresh,
            opening_k_extra: opp_opening_k_extra,
            eval_opening_roads: opp_eval_opening_roads,
            opening_roads_p3: opp_opening_roads_p3,
            tactical_endturn_fix: opp_tactical_endturn_fix,
        };
        let res: Vec<(u8, u8, i32, i32)> = (0..num_pairs)
            .into_par_iter()
            .map(|i| {
                play_hybrid_pair(
                    seed + (i as u64) * 97,
                    &cand,
                    &opp,
                    cbw,
                    cmd,
                    obw,
                    omd,
                    cand_exp_topk,
                    cand_exp_margin,
                    cand_exp_blend,
                )
            })
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        let mut w0 = 0usize;
        let mut w1 = 0usize;
        let mut pw = 0usize;
        let mut ps = 0usize;
        let mut pl = 0usize;
        let mut vp = 0i64;
        for (a, b, v0, v1) in res {
            w0 += a as usize;
            w1 += b as usize;
            match a + b {
                2 => pw += 1,
                1 => ps += 1,
                _ => pl += 1,
            }
            vp += (v0 + v1) as i64;
        }
        (w0, w1, pw, ps, pl, vp, dt)
    });

    let games = 2 * num_pairs;
    let wins = w0 + w1;
    let d = PyDict::new(py);
    d.set_item("games", games)?;
    d.set_item("wins", wins)?;
    d.set_item("win_rate", (wins as f64) / (games.max(1) as f64))?;
    d.set_item("seat0_rate", (w0 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("seat1_rate", (w1 as f64) / (num_pairs.max(1) as f64))?;
    d.set_item("vp_diff", (vp_sum as f64) / (games.max(1) as f64))?;
    d.set_item("pairs_w", pw)?;
    d.set_item("pairs_s", ps)?;
    d.set_item("pairs_l", pl)?;
    d.set_item("elapsed_sec", elapsed)?;
    Ok(d)
}

#[pymodule]
fn catan_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustGame>()?;
    m.add_class::<RustNnue>()?;
    m.add_class::<RustNnueEnsemble>()?;
    m.add_function(wrap_pyfunction!(benchmark_p_vs_p, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_fast_rollouts, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_py_candidates_rollouts, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_rollout_vs_p, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_expectimax_vs_p, m)?)?;
    m.add_function(wrap_pyfunction!(default_leaf_params, m)?)?;
    m.add_function(wrap_pyfunction!(eval_params_vs_params, m)?)?;
    m.add_function(wrap_pyfunction!(eval_split_params, m)?)?;
    m.add_function(wrap_pyfunction!(collect_selfplay_data, m)?)?;
    m.add_function(wrap_pyfunction!(collect_opening_rct_data, m)?)?;
    m.add_function(wrap_pyfunction!(eval_hybrid_vs_hybrid, m)?)?;
    Ok(())
}
