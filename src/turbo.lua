--[[ Turbo Soccer bridge for Nightline Research.
     Freeplay runs its physics entirely on your client (ReplicatedStorage.Shared.Sim.World), with
     Rocket League's own units and constants. This hooks that world's 120 Hz step, asks a brain for
     an action every 8 ticks, and writes it into the car controls before each tick. ]]
local RunService = game:GetService("RunService")
local Players = game:GetService("Players")
local Turbo = {}

local GOAL_Y, GOAL_HALF_W, GOAL_H = 5124.25, 892.755, 642.775

function Turbo.findWorld()
	local ok, w = pcall(filtergc, "table", {Keys = {"car", "ball", "pads", "tickBodies"}}, true)
	if ok and type(w) == "table" and type(w.car) == "table" and w.car.body then return w end
end

-- Online matches run in Shared.Net.Prediction: each tick it takes your controls, records them in
-- `history` (which is what gets sent to the server), and steps its copy of the match. Old matches can
-- linger in memory, so the live one is the one whose tick is moving.
function Turbo.findPrediction()
	local ok, list = pcall(filtergc, "table", {Keys = {"history", "localIndex", "match", "serverTick"}}, false)
	if not ok or type(list) ~= "table" then return nil end
	local cands = {}
	for _, p in list do
		local m = type(p) == "table" and p.localIndex and p.match
		if type(m) == "table" and type(m.cars) == "table" and m.cars[p.localIndex] then table.insert(cands, {p, m.tick}) end
	end
	if #cands == 0 then return nil end
	task.wait(0.25)
	local best
	for _, c in cands do
		local p = c[1]
		if p.match.tick ~= c[2] and (not best or p.match.tick > best.match.tick) then best = p end
	end
	return best
end

-- What the brains read (car, ball, pads, tick), taken live from an online match.
function Turbo.matchView(pred)
	local m, idx = pred.match, pred.localIndex
	local opp, mates = {}, {}
	local function others(wantMates)
		local out = wantMates and mates or opp
		table.clear(out)
		local me = m.cars[idx]
		for i, e in m.cars do
			if i ~= idx and me and e.car and not e.vacant and ((e.team == me.team) == wantMates) then table.insert(out, e.car) end
		end
		return out
	end
	local view = {match = m, prediction = pred, index = idx, isMatch = true}
	function view.isBallScored() return m:isBallScored() end
	return setmetatable(view, {__index = function(_, k)
		if k == "tick" then return m.tick end
		if k == "car" then local e = m.cars[idx] return e and e.car end
		if k == "ball" then return m.ball end
		if k == "pads" then local p = m.pads return (p and p.pads == nil) and {pads = p} or p end
		if k == "opponents" then return others(false) end
		if k == "teammates" then return others(true) end
		if k == "team" then local e = m.cars[idx] return e and e.team end
	end})
end

-- Matches are only driven in a private server where every other player is on your friends list.
local friendCache = {}
function Turbo.matchAllowed()
	if game.PrivateServerId == "" or game.PrivateServerOwnerId == 0 then
		return false, "Matches only work in a private server"
	end
	local lp = Players.LocalPlayer
	for _, p in Players:GetPlayers() do
		if p ~= lp then
			local f = friendCache[p.UserId]
			if f == nil then
				local ok, r = pcall(lp.IsFriendsWith, lp, p.UserId)
				f = ok and r == true
				if ok then friendCache[p.UserId] = f end
			end
			if not f then return false, p.Name .. " is not on your friends list" end
		end
	end
	return true
end

-- Offline modes are always fine: the HUD mode pill says so.
local OFFLINE = {"FREE PLAY", "FREEPLAY", "TRAINING", "LIVRE", "TREINO"}
local pill
function Turbo.mode()
	if not (pill and pill.Parent) then
		pill = nil
		local hud = Players.LocalPlayer.PlayerGui:FindFirstChild("CarSoccerHud")
		local mp = hud and hud:FindFirstChild("ModePill", true)
		local content = mp and mp:FindFirstChild("Content")
		pill = content and content:FindFirstChildWhichIsA("TextLabel")
	end
	return pill and pill.Text or ""
end
function Turbo.isOffline()
	local m = Turbo.mode():upper()
	for _, k in OFFLINE do if m:find(k, 1, true) then return true end end
	return false
end
-- The HUD hides during goal replays; that is not leaving Free Play. Only a different mode name
-- (an online match, the main menu) counts.
function Turbo.leftOffline()
	local m = Turbo.mode()
	if m == "" then return false end
	return not Turbo.isOffline()
end

local ZERO = {0, 0, 0, 0, 0, 0, 0, 0}
local function apply(c, a)
	c.throttle, c.steer, c.pitch, c.yaw, c.roll = a[1], a[2], a[3], a[4], a[5]
	c.jump, c.boost, c.handbrake = a[6] > 0, a[7] > 0, a[8] > 0
end
-- Nexto's own hardcoded speed-flip kickoff (rlbot-support/Nexto/bot.py, KICKOFF_CONTROLS), one row per tick.
local KICKOFF = {}
for _, seg in {
	{44, {1, 0, 0, 0, 0, 0, 1, 0}}, {16, {1, -1, 0, 0, 0, 0, 1, 0}}, {8, {1, 0, 0, 0, 0, 1, 1, 0}},
	{4, {1, 0, 0, 0, 0, 0, 1, 0}}, {4, {1, 0, -0.7, 0.8, 0, 1, 1, 0}}, {52, {1, 0, 1, 0, 0, 0, 1, 0}},
	{40, {1, 0, 0.5, 0, 1, 0, 0, 0}},
} do for _ = 1, seg[1] do table.insert(KICKOFF, seg[2]) end end
Turbo.KICKOFF = KICKOFF

-- In a match: true while the ball sits untouched on the centre spot after the countdown and this car
-- is the one that should take it (closest; with an equally close teammate, the same rule as bot.py).
function Turbo.isKickoffTaker(view)
	local m = view.match
	if m.phase ~= "play" or m.kickoffHit then return false end
	local bp = m.ball.body.pos
	if bp.X ~= 0 or bp.Y ~= 0 then return false end
	local me = m.cars[view.index]
	if not me or not me.car then return false end
	local function d(e) local p = e.car.body.pos return math.sqrt(p.X * p.X + p.Y * p.Y) end
	local mine, best = d(me), math.huge
	for _, e in m.cars do if e.car and not e.vacant then best = math.min(best, d(e)) end end
	if math.abs(best - mine) > 10 then return false end
	for i, e in m.cars do
		if i ~= view.index and e.car and not e.vacant and e.team == me.team and math.abs(d(e) - mine) <= 10 then
			local mx, ox = me.car.body.pos.X, e.car.body.pos.X
			local isLeft = if me.team == 0 then ox < mx else ox > mx
			if not isLeft then return false end
		end
	end
	return true
end

-- Online inputs are quantized before they are recorded; do the same so the server sees what we predict.
local quantize
pcall(function() quantize = require(game:GetService("ReplicatedStorage").Shared.Net.Protocol).quantize end)

function Turbo.driver(opts)
	opts = opts or {}
	local D = {
		on = false, brain = opts.brain, beta = 1, tickSkip = 8, budget = 0.005, invert = false, kickoffs = true,
		-- autoBudget: spend more of each frame when needed so a decision is ready within tickSkip ticks,
		-- the reaction time the AIs were trained with. Late decisions are what gets them faked.
		autoBudget = true, frameMs = 16.7, lastInferMs = 0,
		action = ZERO, last = nil, stats = nil, blocked = nil, onDecision = nil,
		-- lockstep: the physics waits for each decision, so every one lands exactly tickSkip ticks apart
		-- (the game runs slower when the brain is slower than real time).
		lockstep = opts.lockstep or false, lastTick = -math.huge, deciding = false, waitedTicks = 0,
	}
	local world, origStep, alive = nil, nil, true
	local checkedAt, lookedAt, seenTick = 0, 0, nil
	local frameConn = RunService.Heartbeat:Connect(function(dt) D.frameMs = D.frameMs * 0.9 + math.min(dt, 0.2) * 100 end)
	local lastHit, scored = nil, false

	function D.resetStats()
		D.stats = {
			brain = D.brain and D.brain.Name or "?", startedAt = os.time(), ticks = 0, decisions = 0,
			inferMs = 0, inferMax = 0, latencyTicks = 0, touches = 0, shots = 0, goals = 0, ownGoals = 0,
			distSum = 0, speedSum = 0, airTicks = 0, superTicks = 0, boostTicks = 0, confSum = 0,
			attnBall = 0, attnPads = 0, attnSelf = 0, attnSamples = 0, actions = {}, events = {},
			touchTicks = {}, goalTicks = {},
		}
		if D.brain and D.brain.reset then D.brain.reset() end
	end

	local function onTick(w)
		local s = D.stats
		local car, ball = w.car, w.ball.body
		s.ticks += 1
		s.distSum += (ball.pos - car.body.pos).Magnitude
		s.speedSum += car.body.vel.Magnitude
		if not car.isOnGround then s.airTicks += 1 end
		if car.isSupersonic then s.superTicks += 1 end
		if car.isBoosting then s.boostTicks += 1 end
		if lastHit ~= nil and car.ballHitTick ~= lastHit then
			s.touches += 1
			table.insert(s.touchTicks, s.ticks)
			-- A shot = a touch that sends the ball on a path through the goal mouth.
			local v, p, dir = ball.vel, ball.pos, D.invert and -1 or 1
			local kind = "touch"
			if v.Y * dir > 0 then
				local t = (GOAL_Y - p.Y * dir) / (v.Y * dir)
				local x, z = p.X + v.X * t, p.Z + v.Z * t - 325 * t * t
				if t < 4 and math.abs(x) < GOAL_HALF_W and z < GOAL_H + 200 then s.shots += 1 kind = "shot" end
			end
			table.insert(s.events, {t = s.ticks, kind = kind, x = math.floor(p.X), y = math.floor(p.Y), z = math.floor(p.Z),
				speed = math.floor(v.Magnitude)})
		end
		lastHit = car.ballHitTick
		local isScored = w:isBallScored()
		if isScored and not scored then
			local own = (ball.pos.Y > 0) == D.invert
			if own then s.ownGoals += 1 else s.goals += 1 table.insert(s.goalTicks, s.ticks) end
			table.insert(s.events, {t = s.ticks, kind = own and "own goal" or "goal"})
		end
		scored = isScored
	end

	local function unhook()
		if not world then return end
		if world.isMatch then rawset(world.prediction, "step", nil) else rawset(world, "step", nil) end
		world = nil
	end

	local function hookMatch(view)
		if world and world.isMatch and world.prediction == view.prediction then return end
		unhook()
		world = view
		local pred = view.prediction
		local orig = pred.step
		lastHit = view.car and view.car.ballHitTick
		local kickIdx, kickTaker = nil, false
		rawset(pred, "step", function(self, ctrl, ...)
			local driving = D.on and world == view and ctrl ~= nil
			if driving then
				local action = D.action
				-- Kickoff: Nexto plays its scripted speed flip, as it does in RLBot.
				if D.kickoffs and D.brain and D.brain.Name == "Nexto" then
					local m = view.match
					if m.phase == "play" and not m.kickoffHit then
						if kickIdx == nil then kickIdx, kickTaker = 0, Turbo.isKickoffTaker(view) end
						kickIdx += 1
						local bp = m.ball.body.pos
						if kickTaker and KICKOFF[kickIdx] and bp.X == 0 and bp.Y == 0 then action = KICKOFF[kickIdx] end
					else
						kickIdx = nil
					end
				end
				apply(ctrl, action)
				if quantize then pcall(quantize, ctrl) end
			end
			local r = table.pack(orig(self, ctrl, ...))
			if driving and D.stats then pcall(onTick, view) end
			return table.unpack(r, 1, r.n)
		end)
	end

	local function hook(w)
		if world == w then return end
		unhook()
		world = w
		origStep = getmetatable(w).__index.step
		lastHit = w.car.ballHitTick
		rawset(w, "step", function(self, ...)
			local driving = D.on and self == world
			if driving and D.lockstep and not D.matchMode and D.brain and (D.deciding or self.tick - D.lastTick >= D.tickSkip) then
				D.waitedTicks += 1
				return -- hold the physics until the decision for this tick is ready
			end
			if driving then apply(self.car.controls, D.action) end
			local r = table.pack(origStep(self, ...))
			if driving and D.stats then pcall(onTick, self) end
			return table.unpack(r, 1, r.n)
		end)
	end

	function D.world() return world end

	-- Finds what to drive. A live online match wins (the HUD mode pill keeps saying Free Play during
	-- matches, so it cannot tell them apart); otherwise Free Play's own world.
	-- Returns true, or false and a reason (stop = true when driving here is not allowed).
	function D.attach()
		local p = Turbo.findPrediction()
		if p then
			local ok, why = Turbo.matchAllowed()
			if not ok then return false, why, true end
			local view = Turbo.matchView(p)
			hookMatch(view)
			if not D.matchMode and D.brain and D.brain.resetPads then D.brain.resetPads() end
			D.matchMode = true
			D.invert = view.team == 1 -- blue (0) attacks +y, orange (1) attacks -y
		else
			if not Turbo.isOffline() then
				return false, "Only works in Free Play, training, or a match in a private server with friends", false
			end
			local w = Turbo.findWorld()
			if not w then return false, "Could not find the game's physics world", false end
			hook(w)
			if D.matchMode and D.brain and D.brain.resetPads then D.brain.resetPads() end
			D.matchMode = false
			D.invert = D.offlineInvert or false
		end
		if not D.stats then D.resetStats() end
		return true
	end

	-- Returns false and a reason when it refuses to drive.
	function D.setOn(v)
		if v then
			local ok, why = D.attach()
			if not ok then D.on = false return false, why end
		end
		D.on = v and true or false
		D.waiting = false
		if not D.on and world then apply(world.car.controls, ZERO) D.action = ZERO end
		return true
	end

	function D.setBrain(b)
		D.brain = b
		D.action = ZERO
		if b and b.reset then b.reset() end
	end

	-- Watcher, apart from the decision loop so looking for a match never stalls a decision.
	task.spawn(function()
		while alive do
			task.wait(0.25)
			if D.on and os.clock() - checkedAt > 1 then
				checkedAt = os.clock()
				if D.matchMode then
					local ok, why = Turbo.matchAllowed()
					if not ok then D.setOn(false) D.blocked = "Stopped: " .. why end
				end
				-- Every few seconds, or as soon as the world stops ticking, look again: a match may have
				-- started or ended, or you went back to Free Play.
				if D.on then
					local stale = not world or world.tick == seenTick
					seenTick = world and world.tick
					if stale or os.clock() - lookedAt > 3 then
						lookedAt = os.clock()
						local ok, why, stop = D.attach()
						if not ok and stop then
							D.setOn(false) D.blocked = "Stopped: " .. why
						else
							D.waiting = not ok
						end
					end
				end
			end
		end
	end)

	-- Decision loop. A Nexto decision is ~40 ms of Luau, so it is cut into slices of `budget`
	-- seconds per frame; the car keeps its last action until the new one is ready.
	task.spawn(function()
		while alive do
			RunService.Heartbeat:Wait()
			if world and world.tick < D.lastTick then D.lastTick = -math.huge end -- the world was reset
			if D.on and world and D.brain and world.tick - D.lastTick >= D.tickSkip then
				local obsTick = world.tick
				D.lastTick = obsTick
				D.deciding = true
				local ok, err = pcall(function()
					local spent, sliceStart = 0, os.clock()
					local budget = D.budget
					if D.autoBudget and not (D.lockstep and not D.matchMode) then
						-- frames we have before tickSkip ticks pass, minus one for the frame that applies it
						local target = D.tickSkip / 120 * 1000
						local frames = math.max(1, math.floor(target / math.max(D.frameMs, 1)) - 1)
						budget = math.clamp(D.lastInferMs / frames / 1000 * 1.15, D.budget, 0.030)
					end
					local res = D.brain.decide(world, D.action, D.invert, D.beta, function()
						if os.clock() - sliceStart > budget then
							spent += os.clock() - sliceStart
							RunService.Heartbeat:Wait()
							sliceStart = os.clock()
						end
					end)
					spent += os.clock() - sliceStart
					D.lastInferMs = spent * 1000
					if not D.on then return end
					D.action, D.last = res.action, res
					local s = D.stats
					if s then
						s.decisions += 1
						s.inferMs += spent * 1000
						s.inferMax = math.max(s.inferMax, spent * 1000)
						s.latencyTicks += world.tick - obsTick
						s.confSum += res.confidence or 0
						s.actions[res.index] = (s.actions[res.index] or 0) + 1
						if res.attn and res.names then
							s.attnSamples += 1
							for j, n in res.names do
								local a = res.attn[j]
								if n == "ball" then s.attnBall += a elseif n == "you" then s.attnSelf += a else s.attnPads += a end
							end
						end
					end
					if D.onDecision then D.onDecision(D) end
				end)
				D.deciding = false
				if not ok then warn("[Nightline] decision failed: " .. tostring(err)) task.wait(0.5) end
			end
		end
	end)

	function D.summary()
		local s = D.stats
		if not s or s.ticks == 0 then return nil end
		local secs = s.ticks / 120
		local gaps, prev = {}, 0
		for _, t in s.goalTicks do table.insert(gaps, (t - prev) / 120) prev = t end
		local distinct = 0
		for _ in s.actions do distinct += 1 end
		return {
			brain = s.brain, seconds = secs, decisions = s.decisions, decisionsPerSec = s.decisions / secs,
			inferMsAvg = s.decisions > 0 and s.inferMs / s.decisions or 0, inferMsMax = s.inferMax,
			latencyMsAvg = s.decisions > 0 and s.latencyTicks / s.decisions / 120 * 1000 or 0,
			touches = s.touches, touchesPerMin = s.touches / secs * 60, shots = s.shots, goals = s.goals,
			ownGoals = s.ownGoals, goalsPerMin = s.goals / secs * 60, shotAccuracy = s.shots > 0 and s.goals / s.shots or 0,
			firstTouchSec = s.touchTicks[1] and s.touchTicks[1] / 120 or nil, secondsPerGoal = gaps,
			avgBallDist = s.distSum / s.ticks, avgSpeed = s.speedSum / s.ticks,
			airPct = s.airTicks / s.ticks * 100, supersonicPct = s.superTicks / s.ticks * 100,
			boostPct = s.boostTicks / s.ticks * 100, avgConfidence = s.decisions > 0 and s.confSum / s.decisions or 0,
			distinctActions = distinct,
			attention = s.attnSamples > 0 and {ball = s.attnBall / s.attnSamples, self = s.attnSelf / s.attnSamples,
				pads = s.attnPads / s.attnSamples} or nil,
		}
	end

	function D.destroy()
		alive = false
		D.setOn(false)
		unhook()
		frameConn:Disconnect()
	end

	return D
end

return Turbo
