-- gamestate_dataset_cv/src/agent_bridge.lua
-- Live AI Agent Watch Mode bridge for Balatro.
--
-- Exposes a lightweight non-blocking localhost HTTP JSON-RPC server (127.0.0.1:12346)
-- inside Balatro so `python -m training.live_play` can read exact AnteZero-compatible
-- game state dumps and execute native Lua actions on ANY seed/deck/stake you load into.
--
-- Hotkeys (work whenever you are in a run):
--   F9  : Toggle AI Agent Auto-Play ON / PAUSED
--   F10 : Cycle Watch Speed (Slow 1.2s / Normal 0.5s / Fast 0.15s / Turbo 0.0s)
--   F11 : Step Once (let the AI play exactly 1 decision while paused)
--   F8  : Toggle AI Agent HUD banner visibility
--
-- Credits: State dump schema, SMODS compatibility shims, settle predicates, and native
-- action callbacks are adapted from `namecallfilter/antezero` (`mod/src/{core,state,act,server}.lua`).

local socket = require("socket")

local M = {}

local PORT = tonumber(os.getenv("BALATRO_AGENT_PORT")) or 12346

local SPEED_MODES = {
    {name = "Slow (1.2s)",   delay = 1.20},
    {name = "Normal (0.5s)", delay = 0.50},
    {name = "Fast (0.15s)",  delay = 0.15},
    {name = "Turbo (0.0s)",  delay = 0.00},
}

-- ==========================================
-- 1. SELF-CONTAINED JSON ENCODER & DECODER
-- ==========================================

local JSON_NULL = setmetatable({}, {__tostring = function() return "null" end})

local function json_esc(s)
    return (s:gsub('[%c"\\]', function(c)
        if c == '"' then return '\\"'
        elseif c == '\\' then return '\\\\'
        elseif c == '\n' then return '\\n'
        elseif c == '\r' then return '\\r'
        elseif c == '\t' then return '\\t'
        else return string.format('\\u%04x', c:byte()) end
    end))
end

local function json_enc(v, out)
    local t = type(v)
    if t == "nil" or v == JSON_NULL then
        out[#out + 1] = "null"
    elseif t == "boolean" then
        out[#out + 1] = v and "true" or "false"
    elseif t == "number" then
        if v ~= v then out[#out + 1] = '"nan"'
        elseif v == math.huge then out[#out + 1] = '"inf"'
        elseif v == -math.huge then out[#out + 1] = '"-inf"'
        else out[#out + 1] = string.format("%.17g", v) end
    elseif t == "string" then
        out[#out + 1] = '"' .. json_esc(v) .. '"'
    elseif t == "table" then
        if v.__array or v[1] ~= nil or next(v) == nil then
            out[#out + 1] = "["
            for i = 1, #v do
                if i > 1 then out[#out + 1] = "," end
                json_enc(v[i], out)
            end
            out[#out + 1] = "]"
        else
            local keys = {}
            for k in pairs(v) do keys[#keys + 1] = tostring(k) end
            table.sort(keys)
            out[#out + 1] = "{"
            for i, k in ipairs(keys) do
                if i > 1 then out[#out + 1] = "," end
                out[#out + 1] = '"' .. json_esc(k) .. '":'
                local val = v[k]
                if val == nil then val = v[tonumber(k)] end
                json_enc(val, out)
            end
            out[#out + 1] = "}"
        end
    else
        out[#out + 1] = '"<' .. t .. '>"'
    end
end

local function json_encode(v)
    local out = {}
    json_enc(v, out)
    return table.concat(out)
end

-- Minimal recursive-descent JSON decoder (handles objects, arrays, strings, numbers, bools, null)
local function json_decode(str)
    local pos = 1
    local len = #str

    local function skip_ws()
        local _, e = str:find("^[ \t\r\n]*", pos)
        if e then pos = e + 1 end
    end

    local parse_val

    local function parse_str()
        pos = pos + 1 -- skip opening quote
        local chunks = {}
        while pos <= len do
            local c = str:sub(pos, pos)
            if c == '"' then
                pos = pos + 1
                return table.concat(chunks)
            elseif c == '\\' then
                local n = str:sub(pos + 1, pos + 1)
                if n == '"' or n == '\\' or n == '/' then chunks[#chunks + 1] = n; pos = pos + 2
                elseif n == 'b' then chunks[#chunks + 1] = '\b'; pos = pos + 2
                elseif n == 'f' then chunks[#chunks + 1] = '\f'; pos = pos + 2
                elseif n == 'n' then chunks[#chunks + 1] = '\n'; pos = pos + 2
                elseif n == 'r' then chunks[#chunks + 1] = '\r'; pos = pos + 2
                elseif n == 't' then chunks[#chunks + 1] = '\t'; pos = pos + 2
                elseif n == 'u' then
                    local hex = str:sub(pos + 2, pos + 5)
                    local cp = tonumber(hex, 16) or 32
                    chunks[#chunks + 1] = (cp < 128) and string.char(cp) or "?"
                    pos = pos + 6
                else
                    pos = pos + 2
                end
            else
                local s, e = str:find('^[^"\\]+', pos)
                if s then
                    chunks[#chunks + 1] = str:sub(s, e)
                    pos = e + 1
                else
                    pos = pos + 1
                end
            end
        end
        error("unterminated JSON string")
    end

    local function parse_num()
        local s, e = str:find("^-?%d+%.?%d*[eE]?[+-]?%d*", pos)
        if not s then error("invalid JSON number at " .. pos) end
        pos = e + 1
        return tonumber(str:sub(s, e))
    end

    local function parse_arr()
        pos = pos + 1
        local arr = {}
        skip_ws()
        if str:sub(pos, pos) == "]" then pos = pos + 1; return arr end
        while true do
            skip_ws()
            arr[#arr + 1] = parse_val()
            skip_ws()
            local c = str:sub(pos, pos)
            if c == "]" then pos = pos + 1; return arr
            elseif c == "," then pos = pos + 1
            else error("expected ',' or ']' at " .. pos) end
        end
    end

    local function parse_obj()
        pos = pos + 1
        local obj = {}
        skip_ws()
        if str:sub(pos, pos) == "}" then pos = pos + 1; return obj end
        while true do
            skip_ws()
            if str:sub(pos, pos) ~= '"' then error("expected string key at " .. pos) end
            local k = parse_str()
            skip_ws()
            if str:sub(pos, pos) ~= ":" then error("expected ':' at " .. pos) end
            pos = pos + 1
            skip_ws()
            obj[k] = parse_val()
            skip_ws()
            local c = str:sub(pos, pos)
            if c == "}" then pos = pos + 1; return obj
            elseif c == "," then pos = pos + 1
            else error("expected ',' or '}' at " .. pos) end
        end
    end

    parse_val = function()
        skip_ws()
        local c = str:sub(pos, pos)
        if c == '"' then return parse_str()
        elseif c == '{' then return parse_obj()
        elseif c == '[' then return parse_arr()
        elseif c == 't' and str:sub(pos, pos + 3) == "true" then pos = pos + 4; return true
        elseif c == 'f' and str:sub(pos, pos + 4) == "false" then pos = pos + 5; return false
        elseif c == 'n' and str:sub(pos, pos + 3) == "null" then pos = pos + 4; return nil
        else return parse_num() end
    end

    return parse_val()
end

-- ==========================================
-- 2. STATE & RUNTIME TRACKING
-- ==========================================

M.active = false          -- F9 auto-play toggle
M.step_once = false       -- F11 single-step request
M.speed_idx = 2           -- default: Normal (0.5s)
M.hud_visible = true      -- F8 toggle HUD banner
M.port = PORT
M.server_ok = false
M.server_err = nil
M.frame = 0
M.quiet = 0
M.skip_tick = false
M.in_tick = false
M.waiters = {}
M.pack_size = nil
M.client_last_seen = 0
M.run_num = 0
M.step_num = 0
M.last_run_token = ""

local _step_font = nil
local _small_font = nil

M.hud = {
    model = "Not connected (run: python -m training.live_play)",
    status = "IDLE",
    step_id = "",
    last_action = "",
    confidence = "",
    value = "",
    top3 = "",
    error_msg = "",
}

local function now()
    return (love and love.timer and love.timer.getTime()) or os.clock()
end

-- Hook Card.open & Game.start_run to preserve vanilla pack_size under SMODS
local _hooks_installed = false
local function install_hooks()
    if _hooks_installed then return end
    _hooks_installed = true
    if Card and Card.open then
        local orig_open = Card.open
        function Card:open(...)
            if self.ability and self.ability.set == "Booster" and G and G.GAME then
                M.pack_size = self.ability.extra
            end
            return orig_open(self, ...)
        end
    end
    if Game and Game.start_run then
        local orig_start = Game.start_run
        function Game:start_run(...)
            M.pack_size = nil
            M.run_num = M.run_num + 1
            M.step_num = 0
            M.last_run_token = ""
            M.hud.step_id = string.format("%d-0", M.run_num)
            M.hud.last_action = ""
            M.hud.value = ""
            M.hud.top3 = ""
            M.hud.error_msg = ""
            return orig_start(self, ...)
        end
    end
end

local function ensure_run_tracking()
    if not (G and G.GAME and G.STATES) then return end
    local s = G.STATE
    local S = G.STATES
    if s == S.MENU or s == S.SPLASH or G.GAME.round_resets == nil then return end
    local seed = (G.GAME.pseudorandom and G.GAME.pseudorandom.seed) or ""
    local back = (G.GAME.selected_back and G.GAME.selected_back.effect
        and G.GAME.selected_back.effect.center and G.GAME.selected_back.effect.center.key) or ""
    local stake = (G.GAME.stake) or 1
    local tok = string.format("%s:%s:%s", tostring(seed), tostring(back), tostring(stake))
    if M.run_num == 0 then
        M.run_num = 1
        M.step_num = 0
        M.last_run_token = tok
        M.hud.step_id = "1-0"
    elseif M.last_run_token == "" then
        M.last_run_token = tok
    elseif tok ~= M.last_run_token then
        M.run_num = M.run_num + 1
        M.step_num = 0
        M.last_run_token = tok
        M.hud.step_id = string.format("%d-0", M.run_num)
    end
end

-- ==========================================
-- 3. STATE NAME & SETTLE DETECTION
-- ==========================================

local _state_names = nil
local function state_name(s)
    if not _state_names and G and G.STATES then
        _state_names = {}
        for k, v in pairs(G.STATES) do _state_names[v] = k end
    end
    return (_state_names and _state_names[s]) or tostring(s)
end

local KIND_STATE = {
    Arcana = "TAROT_PACK",
    Celestial = "PLANET_PACK",
    Spectral = "SPECTRAL_PACK",
    Standard = "STANDARD_PACK",
    Buffoon = "BUFFOON_PACK",
}

local function opened_booster_kind()
    local b = SMODS and SMODS.OPENED_BOOSTER
    local c = b and b.config and b.config.center
    return c and c.kind or nil
end

local function vanilla_state_name()
    if not (G and G.STATES) then return "UNKNOWN" end
    if G.STATES.SMODS_BOOSTER_OPENED and G.STATE == G.STATES.SMODS_BOOSTER_OPENED then
        return KIND_STATE[opened_booster_kind() or ""] or "SMODS_BOOSTER_OPENED"
    end
    return state_name(G.STATE)
end

local function is_pack_state(s)
    if not (G and G.STATES) then return false end
    s = s or G.STATE
    local S = G.STATES
    return s == S.TAROT_PACK or s == S.PLANET_PACK or s == S.SPECTRAL_PACK
        or s == S.STANDARD_PACK or s == S.BUFFOON_PACK
        or (S.SMODS_BOOSTER_OPENED ~= nil and s == S.SMODS_BOOSTER_OPENED)
end

local function in_run()
    if not (G and G.GAME and G.STATES) then return false end
    local s = G.STATE
    local S = G.STATES
    return s ~= S.MENU and s ~= S.SPLASH and G.GAME.round_resets ~= nil
end

local function is_win_screen()
    return G and G.OVERLAY_MENU ~= nil and G.OVERLAY_MENU.get_UIE_by_ID ~= nil
        and G.OVERLAY_MENU:get_UIE_by_ID("you_win_UI") ~= nil
end

local function is_menu_paused()
    if not G then return false end
    if G.SETTINGS and G.SETTINGS.paused then return true end
    return G.OVERLAY_MENU ~= nil and G.STATE ~= G.STATES.GAME_OVER
end

local function blocking_pending()
    if not (G and G.E_MANAGER and G.E_MANAGER.queues and G.E_MANAGER.queues.base) then return 1 end
    local n = 0
    for _, ev in ipairs(G.E_MANAGER.queues.base) do
        if ev.blocking then n = n + 1 end
    end
    return n
end

local function stable_state()
    if not (G and G.STATES and G.GAME) then return false end
    local s = G.STATE
    local S = G.STATES
    if s == S.SELECTING_HAND then return G.STATE_COMPLETE and G.buttons ~= nil end
    if s == S.SHOP then return G.STATE_COMPLETE and G.shop ~= nil and G.shop_jokers ~= nil end
    if s == S.BLIND_SELECT then return G.STATE_COMPLETE and G.blind_select ~= nil end
    if s == S.ROUND_EVAL then return G.STATE_COMPLETE and G.round_eval ~= nil and G.GAME.current_round.dollars ~= nil end
    if is_pack_state(s) then
        return G.STATE_COMPLETE and G.pack_cards ~= nil and G.pack_cards.cards ~= nil and #G.pack_cards.cards > 0
    end
    if s == S.GAME_OVER then return true end
    return false
end

local function quiet_now()
    if not (G and G.E_MANAGER and G.CONTROLLER and G.GAME) then return false end
    local locked = false
    for _, v in pairs(G.CONTROLLER.locks or {}) do
        if v then locked = true; break end
    end
    return blocking_pending() == 0 and not locked and stable_state() and (G.GAME.STOP_USE or 0) == 0
end

local function is_settled()
    if not in_run() then return false end
    if G.STATE == G.STATES.GAME_OVER then return true end
    if is_menu_paused() then return false end
    return M.quiet >= 4
end

local function mark_action()
    M.quiet = 0
    if not M.in_tick then M.skip_tick = true end
end

local function when_settled(fn, timeout)
    M.waiters[#M.waiters + 1] = {fn = fn, deadline = now() + (timeout or 30), frames = 0}
end

-- ==========================================
-- 4. EXACT ANTEZERO-COMPATIBLE STATE DUMP
-- ==========================================

local VANILLA_SUIT_ORIGINAL = {Diamonds = 0.001, Clubs = 0.002, Hearts = 0.003, Spades = 0.004}
local function vanilla_suit_original(v, suit_name)
    if v and v ~= 0 then
        if SMODS and SMODS.Suits then
            for k, suit in pairs(SMODS.Suits) do
                if VANILLA_SUIT_ORIGINAL[k] and (suit.suit_nominal == v or VANILLA_SUIT_ORIGINAL[k] == v) then
                    return VANILLA_SUIT_ORIGINAL[k]
                end
            end
        end
        for _, orig in pairs(VANILLA_SUIT_ORIGINAL) do
            if orig == v then
                return v
            end
        end
    end
    return VANILLA_SUIT_ORIGINAL[suit_name] or 0.004
end

local function edition_of(c)
    return c.edition and c.edition.type or nil
end

local function highlight_place(c)
    for i, h in ipairs(c.area and c.area.highlighted or {}) do
        if h == c then return i end
    end
    return false
end

local function card_info(c)
    local t = {
        key = c.config and c.config.center_key or "c_base",
        sort_id = c.sort_id or 0,
        edition = edition_of(c) or JSON_NULL,
        debuff = c.debuff or false,
        cost = c.cost or 0,
        sell_cost = c.sell_cost or 0,
        facing = c.facing or "front",
    }
    local ab_set = c.ability and c.ability.set
    if ab_set == "Default" or ab_set == "Enhanced" then
        t.card = c.config and c.config.card_key or "S_A"
        t.highlighted = highlight_place(c)
        t.seal = c.seal or JSON_NULL
        t.rank = c.base and c.base.id or 14
        t.suit = c.base and c.base.suit or "Spades"
        t.bonus = c.ability and c.ability.bonus or 0
        t.perma_bonus = c.ability and c.ability.perma_bonus or 0
        t.times_played = c.base and c.base.times_played or 0
        t.suit_nominal_original = vanilla_suit_original(c.base and c.base.suit_nominal_original, t.suit)
    end
    t.base_cost = c.base_cost or 0
    t.extra_cost = c.extra_cost or 0
    t.added_to_deck = c.added_to_deck or false
    local ab = {}
    for kk, vv in pairs(c.ability or {}) do
        local tv = type(vv)
        if tv == "number" or tv == "string" or tv == "boolean" then
            ab[kk] = vv
        elseif tv == "table" and kk == "extra" then
            local e = {}
            for k3, v3 in pairs(vv) do
                if type(v3) ~= "table" then e[k3] = v3 end
            end
            ab.extra = e
        end
    end
    ab.consumeable = nil
    t.ability = ab
    return t
end

local function area_info(area)
    local out = {__array = true}
    if area and area.cards then
        for i, c in ipairs(area.cards) do out[i] = card_info(c) end
    end
    return out
end

local function vanilla_voucher(v)
    if type(v) ~= "table" then return v end
    local keys = {__array = true}
    for _, k in ipairs(v) do
        if v.spawn == nil or v.spawn[k] then keys[#keys + 1] = k end
    end
    if #keys > 1 then return keys end
    return keys[1]
end

local SMODS_ONLY_RNG = {"^soul_smods_", "^small$", "^big$"}
local function is_smods_only_rng(k)
    local ks = tostring(k)
    for _, pat in ipairs(SMODS_ONLY_RNG) do
        if ks:find(pat) then return true end
    end
    return false
end

local NILS = {
    "blind_on_deck", "blind_selected", "voucher", "pack_cards", "pack_choices", "pack_interrupt",
    "last_hand_played", "last_tarot_planet", "dollar_buffer", "temp_reroll_cost", "temp_handsize",
    "hand_real_limit", "joker_real_limit", "consumable_real_limit", "mail", "consumeable_usage_total",
}
local BLIND_NILS = {"disabled", "only_hand", "discards_sub", "hands_sub"}

local function fill_nulls(t, keys)
    for _, k in ipairs(keys) do
        if t[k] == nil then t[k] = JSON_NULL end
    end
end

local function true_keys(t, keep)
    local out = {__array = true}
    for k, v in pairs(t or {}) do
        if v and (not keep or keep(v)) then out[#out + 1] = k end
    end
    table.sort(out)
    return out
end

local function build_state_table()
    local g = G.GAME
    local cr = g.current_round
    local rr = g.round_resets

    local s = {
        frame = M.frame,
        state = vanilla_state_name(),
        ante = rr.ante,
        round = g.round,
        dollars = g.dollars,
        chips = g.chips,
        hands_left = cr.hands_left,
        discards_left = cr.discards_left,
        reroll_cost = cr.reroll_cost,
        blind = g.blind and {
            name = g.blind.name,
            chips = g.blind.chips,
            disabled = g.blind.disabled,
            dollars = g.blind.dollars,
            mult = g.blind.mult,
            triggered = g.blind.triggered or false,
            prepped = g.blind.prepped or false,
            hands = true_keys(g.blind.hands),
            only_hand = g.blind.only_hand or nil,
            discards_sub = g.blind.discards_sub,
            hands_sub = g.blind.hands_sub,
        } or nil,
        blind_on_deck = g.blind_on_deck,
        blind_states = rr.blind_states,
        blind_choices = rr.blind_choices,
        blind_tags = rr.blind_tags,
        voucher = vanilla_voucher(cr.voucher),
        hand = area_info(G.hand),
        deck = area_info(G.deck),
        discard = area_info(G.discard),
        jokers = area_info(G.jokers),
        consumables = area_info(G.consumeables),
        shop_jokers = area_info(G.shop_jokers),
        shop_vouchers = area_info(G.shop_vouchers),
        shop_booster = area_info(G.shop_booster),
        pack_cards = G.pack_cards and area_info(G.pack_cards) or nil,
        pack_choices = g.pack_choices,
        joker_limit = G.jokers and G.jokers.config.card_limit,
        consumable_limit = G.consumeables and G.consumeables.config.card_limit,
        hand_limit = G.hand and G.hand.config.card_limit,
        hand_real_limit = G.hand and G.hand.config.real_card_limit,
        joker_real_limit = G.jokers and G.jokers.config.real_card_limit,
        consumable_real_limit = G.consumeables and G.consumeables.config.real_card_limit,
        hands = {},
        rng = {},
        won = g.won or false,
        win_notified = g.win_notified or false,
        skips = g.skips or 0,
        free_rerolls = cr.free_rerolls or 0,
        rr_hands = rr.hands,
        rr_discards = rr.discards,
        rr_reroll_cost = rr.reroll_cost,
        interest_cap = g.interest_cap,
        interest_amount = g.interest_amount,
        discount_percent = g.discount_percent,
        bankrupt_at = g.bankrupt_at,
        probabilities = g.probabilities.normal,
        shop_joker_max = g.shop.joker_max,
        tarot_rate = g.tarot_rate,
        planet_rate = g.planet_rate,
        edition_rate = g.edition_rate,
        playing_card_rate = g.playing_card_rate,
        spectral_rate = g.spectral_rate,
        joker_rate = g.joker_rate,
        last_hand_played = g.last_hand_played,
        last_tarot_planet = g.last_tarot_planet,
        most_played = cr.most_played_poker_hand,
        round_dollars = cr.dollars,
        idol = {rank = cr.idol_card.id, suit = cr.idol_card.suit},
        idol_card = {rank = cr.idol_card.rank, suit = cr.idol_card.suit, id = cr.idol_card.id or JSON_NULL},
        mail = cr.mail_card.id,
        mail_card = {rank = cr.mail_card.rank, id = cr.mail_card.id or JSON_NULL},
        ancient = cr.ancient_card.suit,
        castle = cr.castle_card.suit,
        hands_played = g.hands_played,
        hands_played_round = cr.hands_played,
        discards_used = cr.discards_used,
        unused_discards = g.unused_discards,
        ecto_minus = g.ecto_minus or 1,
        gros_michel_extinct = (g.pool_flags and g.pool_flags.gros_michel_extinct) or false,
        boss_rerolled = rr.boss_rerolled or false,
        starting_deck_size = g.starting_deck_size,
        sort_mode = (G.hand and G.hand.config and G.hand.config.sort) or "desc",
        pack_size = M.pack_size or g.pack_size or 0,
        back = g.selected_back and g.selected_back.effect and g.selected_back.effect.center and g.selected_back.effect.center.key or "b_red",
        stake = g.stake or 1,
        win_ante = g.win_ante or 8,
        sort_id = G.sort_id or 1,
        dollar_buffer = g.dollar_buffer,
        rental_rate = g.rental_rate or 3,
        perishable_rounds = g.perishable_rounds or 5,
        joker_buffer = g.joker_buffer or 0,
        consumeable_buffer = g.consumeable_buffer or 0,
        consumeable_usage_total = g.consumeable_usage_total,
        planets_used = true_keys(g.consumeable_usage, function(v) return type(v) == "table" and v.set == "Planet" end),
        shop_open = G.shop ~= nil,
        shop_free = g.shop_free or false,
        shop_d6ed = g.shop_d6ed or false,
        first_shop_buffoon = g.first_shop_buffoon or false,
        reroll_cost_increase = cr.reroll_cost_increase or 0,
        temp_reroll_cost = rr.temp_reroll_cost,
        temp_handsize = rr.temp_handsize,
        round_bonus = {
            next_hands = (g.round_bonus and g.round_bonus.next_hands) or 0,
            discards = (g.round_bonus and g.round_bonus.discards) or 0,
        },
        pack_interrupt = g.PACK_INTERRUPT and state_name(g.PACK_INTERRUPT) or nil,
        facing_blind = g.facing_blind or false,
        last_blind_boss = (g.last_blind and g.last_blind.boss) or false,
        bosses_used = (g.bosses_used and g.bosses_used.boss) or g.bosses_used or {},
        blind_selected = rr.blind and rr.blind.name or nil,
        used_jokers = true_keys(g.used_jokers),
        used_vouchers = true_keys(g.used_vouchers),
    }

    if s.blind then fill_nulls(s.blind, BLIND_NILS) end

    s.used_packs = {__array = true}
    for i, p in ipairs(cr.used_packs or {}) do s.used_packs[i] = p end

    s.orbital_choices = {__array = true}
    for ante, c in pairs(g.orbital_choices or {}) do
        s.orbital_choices[#s.orbital_choices + 1] = {
            ante = ante,
            Small = c.Small or JSON_NULL,
            Big = c.Big or JSON_NULL,
            Boss = c.Boss or JSON_NULL,
        }
    end
    table.sort(s.orbital_choices, function(a, b) return a.ante < b.ante end)

    s.tag_info = {__array = true}
    for i, t in ipairs(g.tags or {}) do
        s.tag_info[i] = {
            key = t.key,
            triggered = t.triggered or false,
            orbital = (t.ability and t.ability.orbital_hand) or JSON_NULL,
        }
    end

    for k, v in pairs(g.hands or {}) do
        s.hands[k] = {
            level = v.level,
            chips = v.chips,
            mult = v.mult,
            played = v.played,
            played_this_round = v.played_this_round,
            visible = v.visible,
        }
    end

    for k, v in pairs(g.pseudorandom or {}) do
        if not is_smods_only_rng(k) then s.rng[k] = v end
    end

    -- Modifiers & starting params matching sim::dump::read_setup
    local mods = {}
    for k, v in pairs(g.modifiers or {}) do
        if type(v) == "table" then
            for k2, v2 in pairs(v) do mods[k .. "." .. tostring(k2)] = v2 end
        else
            mods[k] = v
        end
    end
    s.modifiers = mods
    s.challenge = g.challenge or JSON_NULL
    local sp = g.starting_params or {}
    s.vouchers_in_shop = sp.vouchers_in_shop or JSON_NULL
    s.boosters_in_shop = sp.boosters_in_shop or JSON_NULL
    s.starting_params = {
        ante_scaling = sp.ante_scaling or 1,
        no_faces = sp.no_faces or false,
        erratic_suits_and_ranks = sp.erratic_suits_and_ranks or false,
        play_limit = sp.play_limit or JSON_NULL,
        discard_limit = sp.discard_limit or JSON_NULL,
    }

    local POOLS = {Joker = true, Tarot = true, Planet = true, Spectral = true, Voucher = true}
    s.locked = {__array = true}
    for k, v in pairs(G.P_CENTERS or {}) do
        if v.unlocked == false and POOLS[v.set] then s.locked[#s.locked + 1] = k end
    end
    table.sort(s.locked)

    s.tags_locked = {__array = true}
    for k, v in pairs(G.P_TAGS or {}) do
        if v.requires and not (G.P_CENTERS[v.requires] and G.P_CENTERS[v.requires].discovered) then
            s.tags_locked[#s.tags_locked + 1] = k
        end
    end
    table.sort(s.tags_locked)

    fill_nulls(s, NILS)
    return s
end

-- ==========================================
-- 5. NATIVE LUA ACTION EXECUTOR
-- ==========================================

local function act_fail(msg) error({agent_err = true, msg = msg}, 0) end

local function area_card(area, idx)
    local c = area and area.cards and area.cards[idx]
    if not c then act_fail("no card at index " .. tostring(idx)) end
    return c
end

local function highlight_cards(indices)
    local sorted = {}
    for k, i in ipairs(indices or {}) do sorted[k] = i end
    table.sort(sorted)
    G.hand:unhighlight_all()
    for _, i in ipairs(sorted) do
        local c = area_card(G.hand, i)
        if not c.highlighted then G.hand:add_to_highlighted(c) end
    end
end

local SELECTS = {play = true, discard = true, use = true, buy_and_use = true, pick = true}

local function act_prepare(a)
    if not in_run() then act_fail("not in an active run") end
    if G.STATE == G.STATES.GAME_OVER then act_fail("game over") end
    local k = a.type
    if a.cards and #a.cards > 0 and SELECTS[k] then
        for _, i in ipairs(a.cards) do area_card(G.hand, i) end
        highlight_cards(a.cards)
        mark_action()
        return true
    end
    return false
end

local function act_main(a)
    local k = a.type
    if k == "select_blind" then
        local deck_slot = G.GAME.blind_on_deck
        local key = G.GAME.round_resets.blind_choices[deck_slot]
        G.FUNCS.select_blind({
            config = {ref_table = G.P_BLINDS[key]},
            UIBox = G.blind_select_opts[string.lower(deck_slot)],
        })
    elseif k == "skip_blind" then
        local deck_slot = G.GAME.blind_on_deck
        G.FUNCS.skip_blind({UIBox = G.blind_select_opts[string.lower(deck_slot)]})
    elseif k == "reroll_boss" then
        G.FUNCS.reroll_boss()
    elseif k == "play" then
        G.FUNCS.play_cards_from_highlighted()
    elseif k == "discard" then
        G.FUNCS.discard_cards_from_highlighted()
    elseif k == "use" then
        if not (a.cards and #a.cards > 0) and G.hand then
            G.hand:unhighlight_all()
        end
        G.FUNCS.use_card({config = {ref_table = area_card(G.consumeables, a.index)}})
    elseif k == "sell_joker" then
        G.FUNCS.sell_card({config = {ref_table = area_card(G.jokers, a.index)}})
    elseif k == "sell_consumable" then
        G.FUNCS.sell_card({config = {ref_table = area_card(G.consumeables, a.index)}})
    elseif k == "buy" then
        if G.FUNCS.buy_from_shop({config = {ref_table = area_card(G.shop_jokers, a.index)}}) == false then
            act_fail("no room for card")
        end
    elseif k == "buy_and_use" then
        G.FUNCS.buy_from_shop({config = {ref_table = area_card(G.shop_jokers, a.index), id = "buy_and_use"}})
    elseif k == "redeem" then
        G.FUNCS.use_card({config = {ref_table = area_card(G.shop_vouchers, a.index)}})
    elseif k == "open" then
        G.FUNCS.use_card({config = {ref_table = area_card(G.shop_booster, a.index)}})
    elseif k == "reroll" then
        G.FUNCS.reroll_shop()
    elseif k == "end_shop" then
        G.FUNCS.toggle_shop()
    elseif k == "cash_out" then
        G.FUNCS.cash_out({config = {}})
    elseif k == "pick" then
        G.FUNCS.use_card({config = {ref_table = area_card(G.pack_cards, a.index)}})
    elseif k == "skip_pack" then
        G.FUNCS.skip_booster()
    elseif k == "move_joker" then
        local c = table.remove(G.jokers.cards, a.from)
        table.insert(G.jokers.cards, a.to, c)
        G.jokers:set_ranks()
    elseif k == "move_hand" then
        local c = table.remove(G.hand.cards, a.from)
        table.insert(G.hand.cards, a.to, c)
        G.hand:set_ranks()
    elseif k == "sort_hand" then
        if a.by == "suit" then G.FUNCS.sort_hand_suit() else G.FUNCS.sort_hand_value() end
    else
        act_fail("unknown action type: " .. tostring(k))
    end
    mark_action()
end

-- ==========================================
-- 6. NON-BLOCKING LOCALHOST HTTP RPC SERVER
-- ==========================================

local _sock = nil
local _client = nil
local _buf = ""

local function http_reply(c, id, result, err_msg)
    local body
    if err_msg then
        body = {jsonrpc = "2.0", id = id, error = {code = -32000, message = tostring(err_msg)}}
    else
        body = {jsonrpc = "2.0", id = id, result = result}
    end
    local ok, text = pcall(json_encode, body)
    if not ok then
        text = '{"jsonrpc":"2.0","id":null,"error":{"code":-32000,"message":"JSON encode failed"}}'
    end
    c:settimeout(5)
    c:send(
        "HTTP/1.1 200 OK\r\n"
        .. "Content-Type: application/json\r\n"
        .. "Content-Length: " .. #text .. "\r\n"
        .. "Connection: close\r\n\r\n"
        .. text
    )
    c:close()
end

local function update_hud_from_params(h)
    if type(h) ~= "table" then return end
    if h.model ~= nil then M.hud.model = tostring(h.model) end
    if h.status ~= nil then M.hud.status = tostring(h.status) end
    if h.step_id ~= nil then M.hud.step_id = tostring(h.step_id) end
    if h.last_action ~= nil then M.hud.last_action = tostring(h.last_action) end
    if h.confidence ~= nil then M.hud.confidence = tostring(h.confidence) end
    if h.value ~= nil then M.hud.value = tostring(h.value) end
    if h.top3 ~= nil then M.hud.top3 = tostring(h.top3) end
    if h.error_msg ~= nil then M.hud.error_msg = tostring(h.error_msg) end
end

local function handle_rpc(c, req)
    local id = req.id
    local method = req.method
    local params = type(req.params) == "table" and req.params or {}
    M.client_last_seen = now()
    ensure_run_tracking()

    if method == "status" then
        update_hud_from_params(params.hud)
        local spd = SPEED_MODES[M.speed_idx] or SPEED_MODES[2]
        local seed = (G and G.GAME and G.GAME.pseudorandom and G.GAME.pseudorandom.seed) or ""
        local back = (G and G.GAME and G.GAME.selected_back and G.GAME.selected_back.effect
            and G.GAME.selected_back.effect.center and G.GAME.selected_back.effect.center.key) or ""
        return http_reply(c, id, {
            active = M.active,
            step_once = M.step_once,
            speed_name = spd.name,
            delay = spd.delay,
            in_run = in_run(),
            paused = is_menu_paused(),
            win_screen = is_win_screen(),
            settled = is_settled(),
            state = in_run() and vanilla_state_name() or "MENU",
            seed = seed,
            back = back,
            stake = (G and G.GAME and G.GAME.stake) or 1,
            ante = (G and G.GAME and G.GAME.round_resets and G.GAME.round_resets.ante) or 0,
            round = (G and G.GAME and G.GAME.round) or 0,
            run_num = M.run_num,
            step_num = M.step_num,
            step_id = M.hud.step_id,
        })

    elseif method == "hud" then
        update_hud_from_params(params)
        return http_reply(c, id, {ok = true})

    elseif method == "state" then
        if not in_run() then
            return http_reply(c, id, nil, "not in an active run")
        end
        local function send_state()
            local ok, tbl_or_err = pcall(build_state_table)
            if not ok then
                return http_reply(c, id, nil, "state_table error: " .. tostring(tbl_or_err))
            end
            local ok2, js = pcall(json_encode, tbl_or_err)
            if not ok2 then
                return http_reply(c, id, nil, "json_encode error: " .. tostring(js))
            end
            return http_reply(c, id, {
                state_json = js,
                state = tbl_or_err.state,
                settled = is_settled(),
                seed = (G.GAME.pseudorandom and G.GAME.pseudorandom.seed) or "",
                ante = tbl_or_err.ante,
                round = tbl_or_err.round,
            })
        end
        if params.settle == false or is_settled() then
            return send_state()
        end
        when_settled(function(ok)
            if not ok then
                return http_reply(c, id, nil, "timed out waiting for game to settle")
            end
            send_state()
        end, params.timeout or 20)

    elseif method == "act" then
        local a = params.action
        if type(a) ~= "table" or type(a.type) ~= "string" then
            return http_reply(c, id, nil, "missing params.action.type")
        end
        if params.run_num ~= nil then
            M.run_num = tonumber(params.run_num) or M.run_num
        end
        if params.step_num ~= nil then
            M.step_num = tonumber(params.step_num) or M.step_num
        elseif params.count_step ~= false then
            M.step_num = M.step_num + 1
        end
        if params.step_id ~= nil and tostring(params.step_id) ~= "" then
            M.hud.step_id = tostring(params.step_id)
        else
            M.hud.step_id = string.format("%d-%d", math.max(1, M.run_num), M.step_num)
        end
        update_hud_from_params(params.hud)
        if params.consume_step_once then
            M.step_once = false
        end

        local function finish_reply()
            if params.settle == false then
                return http_reply(c, id, {ok = true, state = in_run() and vanilla_state_name() or "MENU", settled = false})
            end
            when_settled(function(ok)
                http_reply(c, id, {
                    ok = true,
                    settled = ok,
                    state = in_run() and vanilla_state_name() or "MENU",
                })
            end, params.timeout or 25)
        end

        local function run_main()
            local ok, err = pcall(act_main, a)
            if not ok then
                local msg = (type(err) == "table" and err.msg) or tostring(err)
                M.hud.error_msg = msg
                return http_reply(c, id, nil, msg)
            end
            M.hud.error_msg = ""
            finish_reply()
        end

        local function start_act()
            local ok, needs_settle = pcall(act_prepare, a)
            if not ok then
                local msg = (type(needs_settle) == "table" and needs_settle.msg) or tostring(needs_settle)
                M.hud.error_msg = msg
                return http_reply(c, id, nil, msg)
            end
            if needs_settle then
                -- Brief settle so you visibly see the cards highlight before the button triggers
                local hl_frames = (SPEED_MODES[M.speed_idx].delay > 0) and 8 or 2
                M.waiters[#M.waiters + 1] = {
                    fn = function() run_main() end,
                    deadline = now() + 10,
                    frames = 0,
                    min_frames = hl_frames,
                }
            else
                run_main()
            end
        end

        if is_settled() then
            start_act()
        else
            when_settled(function(ok)
                if not ok then
                    return http_reply(c, id, nil, "game did not settle before action")
                end
                start_act()
            end, params.timeout or 20)
        end

    else
        return http_reply(c, id, nil, "unknown method: " .. tostring(method))
    end
end

local function is_allowed_peer(ip)
    if not ip or ip == "" then return true end
    if ip == "127.0.0.1" or ip == "::1" then return true end
    if ip:match("^127%.") or ip:match("^10%.") or ip:match("^192%.168%.") then return true end
    local b2 = tonumber(ip:match("^172%.(%d+)%."))
    if b2 and b2 >= 16 and b2 <= 31 then return true end
    return false
end

local function poll_server()
    if not _sock then return end
    if not _client then
        local c = _sock:accept()
        if not c then return end
        local peer_ip = nil
        if c.getpeername then
            local ok_p, ip_p = pcall(c.getpeername, c)
            if ok_p then peer_ip = ip_p end
        end
        if not is_allowed_peer(peer_ip) then
            pcall(function() c:close() end)
            return
        end
        c:settimeout(0)
        _client = c
        _buf = ""
    end
    local chunk, err, partial = _client:receive(8192)
    _buf = _buf .. (chunk or partial or "")
    local head = _buf:find("\r\n\r\n", 1, true)
    if head then
        local clen = tonumber(_buf:sub(1, head):lower():match("content%-length:%s*(%d+)")) or 0
        if #_buf >= head + 3 + clen then
            local body_str = _buf:sub(head + 4, head + 3 + clen)
            local c = _client
            _client = nil
            _buf = ""
            local ok, req = pcall(json_decode, body_str)
            if ok and type(req) == "table" then
                local ok2, derr = pcall(handle_rpc, c, req)
                if not ok2 then
                    pcall(http_reply, c, req.id, nil, "handler error: " .. tostring(derr))
                end
            else
                pcall(http_reply, c, nil, nil, "invalid JSON request")
            end
            return
        end
    end
    if err and err ~= "timeout" then
        pcall(function() _client:close() end)
        _client = nil
        _buf = ""
    end
end

-- ==========================================
-- 7. PUBLIC LIFECYCLE, HOTKEYS & HUD OVERLAY
-- ==========================================

function M.init()
    install_hooks()
    if _sock then return end
    local s, err = socket.bind("*", PORT)
    local bind_host = "*"
    if not s then
        bind_host = "127.0.0.1"
        s, err = socket.bind("127.0.0.1", PORT)
    end
    if s then
        s:settimeout(0)
        _sock = s
        M.server_ok = true
        print(string.format("AGENT_BRIDGE: Listening on %s:%d (F9=Play/Pause, F10=Speed, F11=Step, F8=HUD)", bind_host, PORT))
    else
        M.server_ok = false
        M.server_err = tostring(err)
        print(string.format("AGENT_BRIDGE: Failed to bind port %d: %s", PORT, tostring(err)))
    end
end

function M.toggle_active(mod)
    M.active = not M.active
    M.step_once = false
    local msg = M.active
        and ("AI AGENT: ACTIVE (" .. SPEED_MODES[M.speed_idx].name .. ") — Press F9 to Pause")
        or "AI AGENT: PAUSED — You have control (F9=Resume, F11=Step 1)"
    if mod then
        mod.capture_flash = 2.5
        mod.capture_flash_text = msg
    end
    print("AGENT_BRIDGE: " .. msg)
end

function M.cycle_speed(mod)
    M.speed_idx = (M.speed_idx % #SPEED_MODES) + 1
    local msg = "AI AGENT SPEED: " .. SPEED_MODES[M.speed_idx].name
    if mod then
        mod.capture_flash = 2.0
        mod.capture_flash_text = msg
    end
    print("AGENT_BRIDGE: " .. msg)
end

function M.trigger_step_once(mod)
    M.active = false
    M.step_once = true
    local msg = "AI AGENT: Stepping 1 decision..."
    if mod then
        mod.capture_flash = 1.5
        mod.capture_flash_text = msg
    end
end

function M.get_speed_label()
    return SPEED_MODES[M.speed_idx].name
end

function M.on_keypressed(key, mod)
    if key == "f9" then
        M.toggle_active(mod)
        return true
    elseif key == "f10" then
        M.cycle_speed(mod)
        return true
    elseif key == "f11" then
        M.trigger_step_once(mod)
        return true
    elseif key == "f8" then
        M.hud_visible = not M.hud_visible
        return true
    end
    return false
end

function M.update(dt)
    install_hooks()
    M.frame = M.frame + 1

    if M.skip_tick then
        M.skip_tick = false
        M.quiet = 0
    elseif quiet_now() then
        M.quiet = M.quiet + 1
    else
        M.quiet = 0
    end

    -- Serve localhost RPC
    poll_server()

    -- Advance settle waiters
    if #M.waiters > 0 then
        local t = now()
        local keep = {}
        local ready = {}
        for _, w in ipairs(M.waiters) do
            w.frames = (w.frames or 0) + 1
            local min_ok = (not w.min_frames) or (w.frames >= w.min_frames)
            if min_ok and is_settled() then
                ready[#ready + 1] = {w, true}
            elseif t > w.deadline then
                ready[#ready + 1] = {w, false}
            else
                keep[#keep + 1] = w
            end
        end
        M.waiters = keep
        M.in_tick = true
        for _, item in ipairs(ready) do
            pcall(item[1].fn, item[2])
        end
        M.in_tick = false
    end
end

function M.draw_hud()
    if not M.hud_visible then return end
    ensure_run_tracking()
    local connected = (now() - M.client_last_seen) < 4.0
    local has_step = (M.hud.step_id ~= "" and M.hud.step_id ~= nil) or (in_run() and M.run_num > 0)
    -- Show HUD whenever active, connected to live_play.py, stepping once, or displaying a tracked step
    if not (M.active or M.step_once or connected or has_step) then return end

    love.graphics.push("all")
    local sw = love.graphics.getWidth()
    if not _step_font then
        local ok_f, f = pcall(love.graphics.newFont, 26)
        _step_font = ok_f and f or love.graphics.getFont()
    end
    if not _small_font then
        local ok_s, fs = pcall(love.graphics.newFont, 13)
        _small_font = ok_s and fs or love.graphics.getFont()
    end

    local step_label = (M.hud.step_id ~= "" and M.hud.step_id) or (M.run_num > 0 and string.format("%d-%d", M.run_num, M.step_num) or "--")
    local badge_w = math.max(138, math.min(200, _step_font:getWidth(step_label) + 34))
    local badge_h = 56
    local badge_x = sw - badge_w - 14
    local badge_y = 8

    local bw = math.min(sw - badge_w - 42, 900)
    local bx = math.max(14, math.floor((sw - badge_w - 22 - bw) * 0.5))
    local by = 8
    local bh = (M.hud.top3 ~= "" or M.hud.error_msg ~= "" or M.hud.last_action ~= "") and 56 or 34

    -- Top-Center Control & Decision Banner
    love.graphics.setColor(0.05, 0.06, 0.10, 0.88)
    love.graphics.rectangle("fill", bx, by, bw, bh, 8, 8)
    if M.hud.error_msg ~= "" then
        love.graphics.setColor(0.95, 0.30, 0.30, 0.95)
    elseif M.active then
        love.graphics.setColor(0.25, 0.90, 0.45, 0.95)
    else
        love.graphics.setColor(0.95, 0.72, 0.22, 0.90)
    end
    love.graphics.setLineWidth(2)
    love.graphics.rectangle("line", bx, by, bw, bh, 8, 8)

    local is_over = (G and G.STATE and G.STATES and G.STATE == G.STATES.GAME_OVER)
    local mode_str = M.active and "PLAYING" or (M.step_once and "STEPPING" or "PAUSED")
    if is_win_screen() then
        mode_str = "WON RUN!"
    elseif is_over then
        mode_str = "GAME OVER (Hold [R] for Run #" .. tostring(M.run_num + 1) .. ")"
    elseif is_menu_paused() then
        mode_str = "MENU PAUSED"
    elseif not connected then
        mode_str = mode_str .. " (START: live_play)"
    end

    local line1 = string.format(
        "AI [%s]: %s  |  %s  |  %s  |  [F9] Play  [F10] Speed  [F11] Step  [F8] Hide",
        step_label,
        mode_str,
        M.hud.model,
        SPEED_MODES[M.speed_idx].name
    )
    if is_over then
        love.graphics.setColor(1.0, 0.45, 0.45, 1.0)
    elseif M.active and connected then
        love.graphics.setColor(0.35, 1.0, 0.55, 1.0)
    elseif not connected then
        love.graphics.setColor(1.0, 0.75, 0.30, 1.0)
    else
        love.graphics.setColor(0.92, 0.94, 0.98, 1.0)
    end
    love.graphics.print(line1, bx + 12, by + 8)

    if M.hud.error_msg ~= "" then
        love.graphics.setColor(1.0, 0.45, 0.45, 1.0)
        love.graphics.print("ERR: " .. M.hud.error_msg, bx + 12, by + 31)
    elseif M.hud.top3 ~= "" or M.hud.last_action ~= "" then
        local parts = {}
        if M.hud.last_action ~= "" then
            parts[#parts + 1] = "Last: " .. M.hud.last_action
        end
        if M.hud.value ~= "" then
            parts[#parts + 1] = M.hud.value
        end
        if M.hud.top3 ~= "" then
            parts[#parts + 1] = "Top-3: " .. M.hud.top3
        end
        love.graphics.setColor(0.82, 0.90, 1.0, 0.98)
        love.graphics.print(table.concat(parts, "   |   "), bx + 12, by + 31)
    end

    -- Top-Right Giant Step Identifier Badge (e.g. "1-19" for Run 1, Step 19)
    love.graphics.setColor(0.04, 0.05, 0.09, 0.94)
    love.graphics.rectangle("fill", badge_x, badge_y, badge_w, badge_h, 10, 10)
    if is_over then
        love.graphics.setColor(0.98, 0.32, 0.32, 0.98)
    elseif M.active and connected then
        love.graphics.setColor(0.28, 0.95, 0.52, 0.98)
    else
        love.graphics.setColor(1.0, 0.84, 0.25, 0.98)
    end
    love.graphics.setLineWidth(2.5)
    love.graphics.rectangle("line", badge_x, badge_y, badge_w, badge_h, 10, 10)

    love.graphics.setFont(_small_font)
    local sub_txt = is_over and string.format("RUN %d LOST", M.run_num)
        or (M.run_num > 0 and string.format("RUN %d | STEP %d", M.run_num, M.step_num) or "STEP ID")
    local sub_w = _small_font:getWidth(sub_txt)
    love.graphics.setColor(0.75, 0.88, 1.0, 0.95)
    love.graphics.print(sub_txt, badge_x + math.floor((badge_w - sub_w) * 0.5), badge_y + 5)

    love.graphics.setFont(_step_font)
    local step_w = _step_font:getWidth(step_label)
    if is_over then
        love.graphics.setColor(1.0, 0.45, 0.45, 1.0)
    else
        love.graphics.setColor(1.0, 0.95, 0.42, 1.0)
    end
    love.graphics.print(step_label, badge_x + math.floor((badge_w - step_w) * 0.5), badge_y + 21)

    love.graphics.pop()
end

return M
