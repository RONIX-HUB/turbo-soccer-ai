--[[ Nightline Research: Turbo Soccer  (free, open source)
     Rocket League AIs flyguy, Nexto and Necto, rebuilt in pure Luau, driving your car in Free Play.
     Source, paper and weights: https://etherealhub.cc/research
     flyguy: adventure-gpt, https://github.com/adventure-gpt/flyguy (MIT; wiring: Janelia FlyEM male CNS, CC BY 4.0)
     Nexto and Necto: Rolv-Arild and contributors, https://github.com/Rolv-Arild/Necto
     License: CC BY-NC-SA 4.0. Free to use, change and share; no commercial use; keep this notice. ]]
local MODULES = {}
MODULES['nexto'] = function(...)
--[[ Nexto in pure Luau.
     Nexto is by Rolv-Arild (github.com/Rolv-Arild/Necto), licensed CC BY-NC-SA 4.0. This port is by
     Nightline Research under the same license: free, open source, no commercial use.
     The weights are the original model's, exported by export_nexto.py (the action head is precomputed). ]]
local Nexto = {}

local LAYOUT = {
	{"qp0w", 4096}, {"qp0b", 128}, {"qp2w", 16384}, {"qp2b", 128},
	{"kv0w", 3072}, {"kv0b", 128}, {"kv2w", 16384}, {"kv2b", 128},
}
for b = 0, 1 do
	for _, n in {
		{"norm1.weight", 128}, {"norm1.bias", 128}, {"norm2.weight", 128}, {"norm2.bias", 128},
		{"attention.in_proj_weight", 49152}, {"attention.in_proj_bias", 384},
		{"attention.out_proj.weight", 16384}, {"attention.out_proj.bias", 128},
		{"norm3.weight", 128}, {"norm3.bias", 128},
		{"linear1.weight", 65536}, {"linear1.bias", 512}, {"linear2.weight", 65536}, {"linear2.bias", 128},
	} do table.insert(LAYOUT, {"b" .. b .. "." .. n[1], n[2]}) end
end
table.insert(LAYOUT, {"headw", 11520})
table.insert(LAYOUT, {"headb", 90})
table.insert(LAYOUT, {"lut", 720})

-- Pure-Luau base64 (used when the executor has no decoder).
local function b64decode(s)
	local map = {}
	local chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
	for i = 1, 64 do map[string.byte(chars, i)] = i - 1 end
	s = s:gsub("[^%w%+/=]", "")
	local n = #s
	local out = buffer.create(n // 4 * 3)
	local o = 0
	for i = 1, n, 4 do
		local a, b, c, d = string.byte(s, i, i + 3)
		local x = map[a] * 262144 + map[b] * 4096 + (map[c] or 0) * 64 + (map[d] or 0)
		buffer.writeu8(out, o, x // 65536) o += 1
		if c ~= 61 then buffer.writeu8(out, o, (x // 256) % 256) o += 1 end
		if d ~= 61 then buffer.writeu8(out, o, x % 256) o += 1 end
	end
	-- "=" at the end means the last group is short
	local exact = buffer.create(o)
	buffer.copy(exact, 0, out, 0, o)
	return exact
end

-- The executor's decoder when it has a working one, else the one above.
function Nexto.decode(b64)
	local raw = (crypt and crypt.base64decode) or base64_decode
	if raw then
		local ok, bytes = pcall(raw, b64)
		if ok and type(bytes) == "string" then return buffer.fromstring(bytes) end
	end
	return b64decode(b64)
end

function Nexto.load(b64)
	local buf = Nexto.decode(b64)
	local W, off = {}, 0
	for _, e in LAYOUT do
		local t = table.create(e[2])
		for i = 1, e[2] do t[i] = buffer.readf32(buf, off) off += 4 end
		W[e[1]] = t
	end
	assert(off == buffer.len(buf), "weights file has the wrong size")
	Nexto.W = W
	-- 90 actions x 8 controls: throttle, steer, pitch, yaw, roll, jump, boost, handbrake.
	local lut = {}
	for a = 1, 90 do
		local r = {}
		for k = 1, 8 do r[k] = W.lut[(a - 1) * 8 + k] end
		lut[a] = r
	end
	Nexto.Actions = lut
	return Nexto
end

-- y = relu?(W x + b), W rows = outputs. nin is always a multiple of 4 here, so the loop is unrolled.
local function linear(W, b, x, nin, nout, out, relu)
	for o = 1, nout do
		local s = b[o]
		local base = (o - 1) * nin
		for i = 1, nin, 4 do
			local k = base + i
			s += W[k] * x[i] + W[k + 1] * x[i + 1] + W[k + 2] * x[i + 2] + W[k + 3] * x[i + 3]
		end
		if relu and s < 0 then s = 0 end
		out[o] = s
	end
	return out
end
-- Same, but W starts at row `row0` of a bigger matrix (the attention in_proj holds Q, K and V).
local function linearAt(W, b, row0, x, nin, nout, out)
	for o = 1, nout do
		local r = row0 + o - 1
		local s = b[r + 1]
		local base = r * nin
		for i = 1, nin, 4 do
			local k = base + i
			s += W[k] * x[i] + W[k + 1] * x[i + 1] + W[k + 2] * x[i + 2] + W[k + 3] * x[i + 3]
		end
		out[o] = s
	end
	return out
end
-- First embedding layer for one entity row: most of the 24 inputs are zero (a boost pad has 6), so
-- only the non-zero columns are summed. Same result as linear().
local nz = table.create(24, 0)
local function linearSparse(W, b, x, nin, nout, out, relu)
	local n = 0
	for i = 1, nin do if x[i] ~= 0 then n += 1 nz[n] = i end end
	for o = 1, nout do
		local s = b[o]
		local base = (o - 1) * nin
		for k = 1, n do local i = nz[k] s += W[base + i] * x[i] end
		if relu and s < 0 then s = 0 end
		out[o] = s
	end
	return out
end
local function layerNorm(x, w, b, n, out)
	local mu = 0
	for i = 1, n do mu += x[i] end
	mu /= n
	local var = 0
	for i = 1, n do local d = x[i] - mu var += d * d end
	local inv = 1 / math.sqrt(var / n + 1e-5)
	for i = 1, n do out[i] = (x[i] - mu) * inv * w[i] + b[i] end
	return out
end

--[[ Multi-head attention (4 heads of 32) of one query over N entity vectors Es, exact, without
     projecting every entity into a key and a value:
       score = q.(Wk e + bk) = (Wk^T q).e + q.bk, and q.bk is the same for every entity, so softmax drops it;
       sum_j w_j (Wv e_j + bv) = Wv (sum_j w_j e_j) + bv, because the weights add up to 1.
     That turns 2 x 16384 multiplies per entity into 2 x 128. Writes the 128 head outputs into `out`,
     and adds each entity's head-averaged weight into `attn` when given. ]]
local u, ebar, sc = table.create(128, 0), table.create(128, 0), {}
local SCALE = 1 / math.sqrt(32)
local function attend(Q, inW, inB, Es, N, out, attn)
	for h = 0, 3 do
		local h0 = h * 32
		for i = 1, 128 do u[i] = 0 end
		for d = 1, 32 do
			local qd = Q[h0 + d] * SCALE
			local base = (128 + h0 + d - 1) * 128
			for i = 1, 128, 4 do
				local k = base + i
				u[i] += qd * inW[k] u[i + 1] += qd * inW[k + 1] u[i + 2] += qd * inW[k + 2] u[i + 3] += qd * inW[k + 3]
			end
		end
		local mx = -math.huge
		for j = 1, N do
			local e, s = Es[j], 0
			for i = 1, 128, 4 do s += u[i] * e[i] + u[i + 1] * e[i + 1] + u[i + 2] * e[i + 2] + u[i + 3] * e[i + 3] end
			sc[j] = s
			if s > mx then mx = s end
		end
		local sum = 0
		for j = 1, N do local x = math.exp(sc[j] - mx) sc[j] = x sum += x end
		for i = 1, 128 do ebar[i] = 0 end
		for j = 1, N do
			local w, e = sc[j] / sum, Es[j]
			if attn then attn[j] += w / 4 end
			for i = 1, 128, 4 do
				ebar[i] += w * e[i] ebar[i + 1] += w * e[i + 1] ebar[i + 2] += w * e[i + 2] ebar[i + 3] += w * e[i + 3]
			end
		end
		for d = 1, 32 do
			local r = 256 + h0 + d - 1
			local base, s = r * 128, inB[r + 1]
			for i = 1, 128, 4 do
				local k = base + i
				s += inW[k] * ebar[i] + inW[k + 1] * ebar[i + 1] + inW[k + 2] * ebar[i + 2] + inW[k + 3] * ebar[i + 3]
			end
			out[h0 + d] = s
		end
	end
end

local t1, t2 = table.create(512, 0), table.create(128, 0)
local E, EN = {}, {}
local function rows(list, n) for j = #list + 1, n do list[j] = table.create(128, 0) end return list end
--[[ q: 32 numbers (the car itself + its last action). kv: list of 24-number rows (cars, ball, boost pads).
     Returns 90 logits and the attention each entity got (averaged over heads, last block). ]]
function Nexto.forward(q, kv, pause)
	local W = Nexto.W
	local N = #kv
	local x = linear(W.qp2w, W.qp2b, linear(W.qp0w, W.qp0b, q, 32, 128, table.create(128, 0), true), 128, 128, table.create(128, 0), true)
	rows(E, N) rows(EN, N)
	for j = 1, N do
		linear(W.kv2w, W.kv2b, linearSparse(W.kv0w, W.kv0b, kv[j], 24, 128, t2, true), 128, 128, E[j], true)
		if pause and j % 4 == 0 then pause() end
	end
	local attn = table.create(N, 0)
	local qn, Q, out = table.create(128, 0), table.create(128, 0), table.create(128, 0)
	for b = 0, 1 do
		local p = "b" .. b .. "."
		local inW, inB = W[p .. "attention.in_proj_weight"], W[p .. "attention.in_proj_bias"]
		layerNorm(x, W[p .. "norm1.weight"], W[p .. "norm1.bias"], 128, qn)
		linearAt(inW, inB, 0, qn, 128, 128, Q)
		local n2w, n2b = W[p .. "norm2.weight"], W[p .. "norm2.bias"]
		for j = 1, N do layerNorm(E[j], n2w, n2b, 128, EN[j]) end
		attend(Q, inW, inB, EN, N, out, b == 1 and attn or nil)
		linear(W[p .. "attention.out_proj.weight"], W[p .. "attention.out_proj.bias"], out, 128, 128, t2, false)
		for i = 1, 128 do x[i] += t2[i] end
		layerNorm(x, W[p .. "norm3.weight"], W[p .. "norm3.bias"], 128, qn)
		if pause then pause() end
		linear(W[p .. "linear1.weight"], W[p .. "linear1.bias"], qn, 128, 512, t1, true)
		linear(W[p .. "linear2.weight"], W[p .. "linear2.bias"], t1, 512, 128, t2, false)
		for i = 1, 128 do x[i] += t2[i] end
	end
	for i = 1, 128 do if x[i] < 0 then x[i] = 0 end end
	local logits = linear(W.headw, W.headb, x, 128, 90, table.create(90, 0), false)
	return logits, attn
end

-- beta 1 = always the best action (what Nexto uses in matches); lower = more random.
function Nexto.pick(logits, beta)
	beta = beta or 1
	if beta >= 1 then
		local best, bi = -math.huge, 1
		for i = 1, #logits do if logits[i] > best then best, bi = logits[i], i end end
		return bi
	end
	local k = beta <= 0 and 0 or math.log((beta + 1) / (1 - beta)) / math.log(3)
	local mx = -math.huge
	for i = 1, #logits do if logits[i] * k > mx then mx = logits[i] * k end end
	local sum, ps = 0, {}
	for i = 1, #logits do ps[i] = math.exp(logits[i] * k - mx) sum += ps[i] end
	local r = math.random() * sum
	for i = 1, #logits do r -= ps[i] if r <= 0 then return i end end
	return #logits
end
Nexto.linear, Nexto.linearAt, Nexto.layerNorm, Nexto.linearSparse, Nexto.attend = linear, linearAt, layerNorm, linearSparse, attend

---------------------------------------------------------------------------------------------------
-- Observation (nexto_obs.py, NextoObsBuilder) for a Turbo Soccer world.
local POS, VEL, FW, UP, ANG = 6, 9, 12, 15, 18 -- 1-based starts of each vector in a 24-wide row
local VECS = {POS, VEL, FW, UP, ANG}
local function put(r, i, v) r[i], r[i + 1], r[i + 2] = v.X, v.Y, v.Z end
local function hasFlip(car)
	if car.isOnGround then return 1 end
	if car.hasDoubleJumped or car.hasFlipped then return 0 end
	return (car.airTimeSinceJump or 0) < 1.25 and 1 or 0
end
Nexto.put, Nexto.hasFlip, Nexto.VECS = put, hasFlip, VECS

local function finish(r, invert)
	if invert then for _, i in VECS do r[i], r[i + 1] = -r[i], -r[i + 1] end end
	for i = 6, 11 do r[i] /= 2300 end
	for i = 18, 20 do r[i] /= 5.5 end
	return r
end

function Nexto.observe(w, prev, invert)
	local car, b = w.car, w.car.body
	local me = table.create(24, 0)
	me[1], me[2] = 1, 1 -- you, and on your own team (as in training)
	put(me, POS, b.pos) put(me, VEL, b.vel) put(me, FW, b.fwd) put(me, UP, b.up) put(me, ANG, b.angVel)
	me[21] = (car.boost or 0) / 100
	me[22] = car.isDemoed and 1 or 0
	me[23] = car.isOnGround and 1 or 0
	me[24] = hasFlip(car)
	finish(me, invert)
	local kv, names = {me}, {"you"}
	local ball = table.create(24, 0)
	ball[4] = 1
	put(ball, POS, w.ball.body.pos) put(ball, VEL, w.ball.body.vel) put(ball, ANG, w.ball.body.angVel)
	table.insert(kv, finish(ball, invert)) table.insert(names, "ball")
	for i, p in w.pads.pads do
		local r = table.create(24, 0)
		r[5] = 1
		put(r, POS, p.pos)
		r[21] = p.isBig and 1 or 0.12
		r[22] = p.isActive and 1 or 0
		table.insert(kv, finish(r, invert)) table.insert(names, (p.isBig and "big boost " or "small boost ") .. i)
	end
	-- Other cars (online matches): IS_MATE = column 2, IS_OPP = column 3, as in nexto_obs.py.
	for _, list in {{w.teammates, 2, "teammate"}, {w.opponents, 3, "opponent"}} do
		for _, oc in list[1] or {} do
			local ob, r = oc.body, table.create(24, 0)
			r[list[2]] = 1
			put(r, POS, ob.pos) put(r, VEL, ob.vel) put(r, FW, ob.fwd) put(r, UP, ob.up) put(r, ANG, ob.angVel)
			r[21] = (oc.boost or 0) / 100
			r[22] = oc.isDemoed and 1 or 0
			r[23] = oc.isOnGround and 1 or 0
			r[24] = hasFlip(oc)
			table.insert(kv, finish(r, invert)) table.insert(names, list[3])
		end
	end
	local q = table.create(32, 0)
	for i = 1, 24 do q[i] = me[i] end
	for i = 1, 8 do q[24 + i] = prev[i] end
	-- Relative to the car: subtract its position, then rotate so it faces +y.
	local qx, qy, qz = q[POS], q[POS + 1], q[POS + 2]
	local th = math.atan2(q[FW], q[FW + 1])
	local ct, st = math.cos(th), math.sin(th)
	for _, r in kv do
		r[POS] -= qx r[POS + 1] -= qy r[POS + 2] -= qz
		for _, i in VECS do
			local x, y = r[i], r[i + 1]
			r[i], r[i + 1] = ct * x - st * y, st * x + ct * y
		end
	end
	return q, kv, names
end

-- Same call for every brain: returns {action = 8 controls, index, confidence, attn, names, logits}.
function Nexto.decide(w, prev, invert, beta, pause)
	local q, kv, names = Nexto.observe(w, prev, invert)
	local logits, attn = Nexto.forward(q, kv, pause)
	local idx = Nexto.pick(logits, beta)
	local mx, sum = -math.huge, 0
	for i = 1, 90 do if logits[i] > mx then mx = logits[i] end end
	for i = 1, 90 do sum += math.exp(logits[i] - mx) end
	return {action = Nexto.Actions[idx], index = idx, confidence = math.exp(logits[idx] - mx) / sum,
		attn = attn, names = names, logits = logits, entities = #kv}
end
Nexto.Name = "Nexto"

return Nexto

end
MODULES['necto'] = function(...)
--[[ Necto in pure Luau. Necto is by Rolv-Arild and contributors (github.com/Rolv-Arild/Necto),
     licensed CC BY-NC-SA 4.0. Port by Nightline Research under the same license.
     One attention block, five action heads (throttle, steer, jump, boost, handbrake).
     The observation copies necto_obs.py exactly, including its boost-pad timer quirk. ]]
return function(Nexto)
	local Necto = {Name = "Necto"}
	local linear, linearAt = Nexto.linear, Nexto.linearAt
	local put, hasFlip, VECS = Nexto.put, Nexto.hasFlip, Nexto.VECS
	local SIZES = {4096, 128, 16384, 128, 3072, 128, 16384, 128, 49152, 384, 16384, 128, 32768, 256, 32768, 128, 1536, 12}
	local KEYS = {"qp0w", "qp0b", "qp2w", "qp2b", "kv0w", "kv0b", "kv2w", "kv2b", "inW", "inB", "outW", "outB",
		"l1w", "l1b", "l2w", "l2b", "headw", "headb"}

	function Necto.load(b64)
		local buf = Nexto.decode(b64)
		local W, off = {}, 0
		for k, n in SIZES do
			local t = table.create(n)
			for i = 1, n do t[i] = buffer.readf32(buf, off) off += 4 end
			W[KEYS[k]] = t
		end
		assert(off == buffer.len(buf), "Necto weights have the wrong size")
		Necto.W = W
		return Necto
	end

	local linearSparse, attend = Nexto.linearSparse, Nexto.attend
	local t1, t2 = table.create(256, 0), table.create(128, 0)
	local E = {}
	function Necto.forward(q, kv, pause)
		local W, N = Necto.W, #kv
		local x = linear(W.qp2w, W.qp2b, linear(W.qp0w, W.qp0b, q, 32, 128, table.create(128, 0), true), 128, 128, table.create(128, 0), true)
		local Q = linearAt(W.inW, W.inB, 0, x, 128, 128, table.create(128, 0))
		for j = #E + 1, N do E[j] = table.create(128, 0) end
		for j = 1, N do
			linear(W.kv2w, W.kv2b, linearSparse(W.kv0w, W.kv0b, kv[j], 24, 128, t2, true), 128, 128, E[j], true)
			if pause and j % 4 == 0 then pause() end
		end
		local out, attn = table.create(128, 0), table.create(N, 0)
		attend(Q, W.inW, W.inB, E, N, out, attn)
		linear(W.outW, W.outB, out, 128, 128, t2, false)
		for i = 1, 128 do x[i] += t2[i] end
		linear(W.l1w, W.l1b, x, 128, 256, t1, true)
		linear(W.l2w, W.l2b, t1, 256, 128, t2, false)
		for i = 1, 128 do x[i] += t2[i] if x[i] < 0 then x[i] = 0 end end
		return linear(W.headw, W.headb, x, 128, 12, table.create(12, 0), false), attn
	end

	-- necto_obs.py keeps timers between decisions.
	local boostTimers, demoTimer = {}, 0
	function Necto.reset() boostTimers, demoTimer = {}, 0 end

	function Necto.observe(w, prev, invert)
		local kv, names = {}, {}
		local ball = table.create(24, 0)
		ball[4] = 1
		put(ball, 6, w.ball.body.pos) put(ball, 9, w.ball.body.vel) put(ball, 18, w.ball.body.angVel)
		table.insert(kv, ball) table.insert(names, "ball")
		local car, b = w.car, w.car.body
		local me = table.create(24, 0)
		me[1], me[2] = 1, 1
		put(me, 6, b.pos) put(me, 9, b.vel) put(me, 12, b.fwd) put(me, 15, b.up) put(me, 18, b.angVel)
		me[21] = (car.boost or 0) / 100
		if demoTimer <= 0 then demoTimer = 3 else demoTimer = math.max(demoTimer - 8 / 120, 0) end
		me[22] = demoTimer / 10
		me[23] = car.isOnGround and 1 or 0
		me[24] = hasFlip(car)
		table.insert(kv, me) table.insert(names, "you")
		for i, p in w.pads.pads do
			local r = table.create(24, 0)
			r[5] = 1
			put(r, 6, p.pos)
			r[21] = p.isBig and 1 or 0.12
			local active = p.isActive and 1 or 0
			local t = boostTimers[i] or 0
			if active == 1 and t == 0 then t = p.isBig and 1 or 0.4 end
			t *= active
			r[22] = t
			boostTimers[i] = math.max(t - 8 / 1200, 0)
			table.insert(kv, r) table.insert(names, (p.isBig and "big boost " or "small boost ") .. i)
		end
		for _, list in {{w.teammates, 2, "teammate"}, {w.opponents, 3, "opponent"}} do
			for _, oc in list[1] or {} do
				local ob, r = oc.body, table.create(24, 0)
				r[list[2]] = 1
				put(r, 6, ob.pos) put(r, 9, ob.vel) put(r, 12, ob.fwd) put(r, 15, ob.up) put(r, 18, ob.angVel)
				r[21] = (oc.boost or 0) / 100
				r[22] = oc.isDemoed and 0.3 or 0
				r[23] = oc.isOnGround and 1 or 0
				r[24] = hasFlip(oc)
				table.insert(kv, r) table.insert(names, list[3])
			end
		end
		for _, r in kv do
			if invert then for _, i in VECS do r[i], r[i + 1] = -r[i], -r[i + 1] end end
			for i = 6, 11 do r[i] /= 2300 end
			for i = 18, 20 do r[i] /= 5.5 end
		end
		local q = table.create(32, 0)
		for i = 1, 24 do q[i] = me[i] end
		for i = 1, 8 do q[24 + i] = prev[i] end
		for _, r in kv do for i = 6, 11 do r[i] -= q[i] end end
		return q, kv, names
	end

	local HEADS = {{1, 3}, {4, 6}, {7, 8}, {9, 10}, {11, 12}}
	function Necto.decide(w, prev, invert, beta, pause)
		local q, kv, names = Necto.observe(w, prev, invert)
		local logits, attn = Necto.forward(q, kv, pause)
		local pick, conf = {}, 1
		for h, r in HEADS do
			local sub = {}
			for i = r[1], r[2] do table.insert(sub, logits[i]) end
			local k = Nexto.pick(sub, beta)
			local mx, sum = -math.huge, 0
			for _, v in sub do if v > mx then mx = v end end
			for _, v in sub do sum += math.exp(v - mx) end
			conf *= math.exp(sub[k] - mx) / sum
			pick[h] = k - 1
		end
		local th, st, jump, boost, hb = pick[1] - 1, pick[2] - 1, pick[3], pick[4], pick[5]
		local action = {th, st, th, st * (1 - hb), st * hb, jump, boost, hb}
		return {action = action, index = pick[1] * 48 + pick[2] * 16 + jump * 8 + boost * 4 + hb * 2 + 1, confidence = conf,
			attn = attn, names = names, logits = logits, entities = #kv}
	end

	return Necto
end

end
MODULES['flyguy'] = function(...)
--[[ flyguy in pure Luau. flyguy is by adventure-gpt (github.com/adventure-gpt/flyguy), MIT license.
     Its network is wired like the male fruit fly's central nervous system (Janelia FlyEM male CNS
     connectome, CC BY 4.0): 102,367 of its 166,700 neurons and 2,992,734 connections take part.
     Each hop is stored by SOURCE neuron, so a neuron that does not fire skips all its connections:
     about a third of the 3.7 million connection steps carry signal in a typical decision.
     The observation copies flyguy/obs.py (517 numbers, with ball path and other-car inputs). ]]
return function(Nexto)
	local Fly = {Name = "flyguy"}
	-- flyguy/actions.py: the same 90 actions as Nexto (throttle, steer, pitch, yaw, roll, jump, boost, handbrake).
	local ACTIONS = {}
	for _, th in {-1, 0, 1} do for _, st in {-1, 0, 1} do for _, bo in {0, 1} do for _, hb in {0, 1} do
		if not (bo == 1 and th ~= 1) then table.insert(ACTIONS, {bo == 1 and 1 or th, st, 0, st, 0, 0, bo, hb}) end
	end end end end
	for _, pi in {-1, 0, 1} do for _, ya in {-1, 0, 1} do for _, ro in {-1, 0, 1} do for _, ju in {0, 1} do for _, bo in {0, 1} do
		if not (ju == 1 and ya ~= 0) and not (pi == 0 and ro == 0 and ju == 0) then
			local hb = (ju == 1 and (pi ~= 0 or ya ~= 0 or ro ~= 0)) and 1 or 0
			table.insert(ACTIONS, {bo, ya, pi, ya, ro, ju, bo, hb})
		end
	end end end end end
	assert(#ACTIONS == 90)
	Fly.Actions = ACTIONS
	local LAYOUT = {
		{"in_crow", "i4"}, {"in_ci", "u2"}, {"in_w", "f4"}, {"in_b", "f4"}, {"g0", "f4"}, {"t0", "f4"},
	}
	for k = 0, 2 do
		for _, e in {{"crow", "i4"}, {"ci", "u2"}, {"w", "f4"}, {"g", "f4"}, {"t", "f4"}, {"d", "i4"}} do
			table.insert(LAYOUT, {("h%d_%s"):format(k, e[1]), e[2]})
		end
	end
	for _, e in {{"dn", "i4"}, {"ow", "f4"}, {"ob", "f4"}} do table.insert(LAYOUT, e) end
	local SIZES = {16895, 270304, 270304, 16894, 16894, 16894,
		16895, 771482, 771482, 46393, 46393, 46393,
		46394, 2569085, 2569085, 37748, 37748, 37748,
		37749, 347491, 347491, 1332, 1332, 1332,
		1332, 119880, 90}
	local N0, OBS = 16894, 517
	local HOPN = {46393, 37748, 1332}

	-- Small arrays become Luau tables; the big connection lists stay in buffers (26 MB instead of ~120 MB of tables).
	local B, T = {}, {}
	function Fly.load(b64)
		local buf = Nexto.decode(b64)
		local off = 0
		for i, e in LAYOUT do
			local name, kind, n = e[1], e[2], SIZES[i]
			local width = kind == "u2" and 2 or 4
			if n > 200000 then
				local b = buffer.create(n * width)
				buffer.copy(b, 0, buf, off, n * width)
				B[name] = b
			else
				local t = table.create(n)
				local rd = kind == "f4" and buffer.readf32 or kind == "i4" and buffer.readi32 or buffer.readu16
				for j = 1, n do t[j] = rd(buf, off + (j - 1) * width) end
				T[name] = t
			end
			off += n * width
		end
		assert(off == buffer.len(buf), "flyguy weights have the wrong size")
		return Fly
	end

	local drive, h0 = table.create(N0, 0), table.create(N0, 0)
	local zs = {table.create(HOPN[1], 0), table.create(HOPN[2], 0), table.create(HOPN[3], 0)}
	local hs = {table.create(HOPN[1], 0), table.create(HOPN[2], 0), table.create(HOPN[3], 0)}
	Fly.lastSteps = 0
	Fly.ghost = false
	Fly.lastFiring = 0

	-- x: 517 numbers. Returns 90 logits.
	function Fly.forward(x, pause)
		local inCrow, inW, inB, g0, t0 = T.in_crow, B.in_w, T.in_b, T.g0, T.t0
		local inCi = B.in_ci
		local readf, readu = buffer.readf32, buffer.readu16
		for r = 1, N0 do
			local a, b = inCrow[r], inCrow[r + 1] - 1
			local s = inB[r]
			for j = a, b do s += readf(inW, j * 4) * x[readu(inCi, j * 2) + 1] end
			drive[r] = s
			local v = g0[r] * s - t0[r]
			h0[r] = v > 0 and v or 0
			if pause and r % 2048 == 0 then pause() end
		end
		local h, steps, firing = h0, 0, 0
		for k = 1, 3 do
			local p = "h" .. (k - 1) .. "_"
			local crow, ci, w = T[p .. "crow"], B[p .. "ci"], B[p .. "w"]
			local gain, thr, drow = T[p .. "g"], T[p .. "t"], T[p .. "d"]
			local z, n = zs[k], HOPN[k]
			for i = 1, n do z[i] = 0 end
			for s = 1, #crow - 1 do
				local v = h[s]
				if v > 0 then
					firing += 1
					local a, b = crow[s], crow[s + 1] - 1
					for j = a, b do
						local t = readu(ci, j * 2) + 1
						z[t] += readf(w, j * 4) * v
					end
					steps += b - a + 1
					if pause and firing % 64 == 0 then pause() end
				end
			end
			local out = hs[k]
			for i = 1, n do
				local d = drow[i]
				local zi = z[i]
				if d >= 0 then zi += drive[d + 1] end
				local v = gain[i] * zi - thr[i]
				out[i] = v > 0 and v or 0
			end
			h = out
		end
		Fly.lastSteps, Fly.lastFiring = steps, firing
		local dn, ow, ob = T.dn, T.ow, T.ob
		local nd = #dn
		local logits = table.create(90, 0)
		for a = 1, 90 do
			local s, base = ob[a], (a - 1) * nd
			for i = 1, nd do
				local v = h[dn[i] + 1]
				if v > 0 then s += ow[base + i] * v end
			end
			logits[a] = s
		end
		return logits
	end

	---------------------------------------------------------------------------------------------
	-- Observation (flyguy/obs.py) for a Turbo Soccer world. Canonical frame: you attack +y.
	local FX, FY, FZ = 4096, 5120, 2044
	local DIST, VEL, BVEL, ANG, BANG = 5000, 2300, 6000, 5.5, 6
	local BALL_R, GRAV, REST, DRAG = 92.75, 650, 0.6, 0.03
	local PADS = {{0, -4240}, {-1792, -4184}, {1792, -4184}, {-3072, -4096}, {3072, -4096}, {-940, -3308}, {940, -3308},
		{0, -2816}, {-3584, -2484}, {3584, -2484}, {-1788, -2300}, {1788, -2300}, {-2048, -1036}, {2048, -1036}, {0, -1024},
		{-3584, 0}, {-1024, 0}, {1024, 0}, {3584, 0}, {0, 1024}, {-2048, 1036}, {2048, 1036}, {-1788, 2300}, {1788, 2300},
		{-3584, 2484}, {3584, 2484}, {0, 2816}, {-940, 3308}, {940, 3308}, {-3072, 4096}, {3072, 4096}, {-1792, 4184},
		{1792, 4184}, {0, 4240}}
	local PADZ = {}
	for i, p in PADS do PADZ[i] = (math.abs(p[1]) == 3072 or math.abs(p[1]) == 3584) and math.abs(p[2]) ~= 2484 and 73 or 70 end
	local COOLDOWN = {}
	for i = 1, 34 do COOLDOWN[i] = PADZ[i] == 73 and 10 or 4 end

	local padMap, padMapInvert = nil, nil
	local function mapPads(w, invert)
		if padMap and padMapInvert == invert then return padMap end
		padMap, padMapInvert = {}, invert
		for i, p in PADS do
			local x, y = p[1], p[2]
			if invert then x, y = -x, -y end
			local best, bd = nil, math.huge
			for j, gp in w.pads.pads do
				local d = math.abs(gp.pos.X - x) + math.abs(gp.pos.Y - y)
				if d < bd then best, bd = j, d end
			end
			padMap[i] = best
		end
		return padMap
	end
	Fly.resetPads = function() padMap = nil end

	local function fold(x, lim)
		local m = (x + lim) % (4 * lim)
		return m < 2 * lim and m - lim or 3 * lim - m
	end

	local x = table.create(OBS, 0)
	function Fly.observe(w, prev, invert)
		for i = 1, OBS do x[i] = 0 end
		local car, b = w.car, w.car.body
		local m = invert and -1 or 1
		local function v3(v) return v.X * m, v.Y * m, v.Z end
		local px, py, pz = v3(b.pos)
		local vx, vy, vz = v3(b.vel)
		local ax, ay, az = v3(b.angVel)
		local fx, fy, fz = v3(b.fwd)
		local ux, uy, uz = v3(b.up)
		local rx, ry, rz = uy * fz - uz * fy, uz * fx - ux * fz, ux * fy - uy * fx -- right = up x fwd
		local function loc(a, bb, c) return fx * a + fy * bb + fz * c, rx * a + ry * bb + rz * c, ux * a + uy * bb + uz * c end
		local i = 0
		local function put(...) for _, v in {...} do i += 1 x[i] = v end end
		put(px / FX, py / FY, pz / FZ, vx / VEL, vy / VEL, vz / VEL, ax / ANG, ay / ANG, az / ANG, fx, fy, fz, ux, uy, uz)
		local lx, ly, lz = loc(vx, vy, vz) put(lx / VEL, ly / VEL, lz / VEL)
		lx, ly, lz = loc(ax, ay, az) put(lx / ANG, ly / ANG, lz / ANG)
		put((car.boost or 0) / 100)
		local onGround = car.isOnGround and true or false
		local jumped, dbl, flipped = car.hasJumped and true or false, car.hasDoubleJumped and true or false, car.hasFlipped and true or false
		local can, left
		if jumped then
			local timeout = 1.25 - (car.airTimeSinceJump or 0)
			can = not onGround and not flipped and not dbl and timeout > 0
			left = math.clamp(timeout, 0, 1.25)
		else
			can = not onGround and not flipped and not dbl
			left = 1.25
		end
		local function f(v) return v and 1 or 0 end
		put(f(onGround), f(jumped), f(dbl), f(flipped), f(car.isJumping), f(car.isFlipping), f(can), f(car.isSupersonic), f(car.isDemoed))
		put(can and left / 1.25 or 0, car.isDemoed and (car.demoTimer or 0) / 3 or 0)
		-- ball
		local ball = w.ball.body
		local bx, by, bz = v3(ball.pos)
		local bvx, bvy, bvz = v3(ball.vel)
		local bax, bay, baz = v3(ball.angVel)
		put(bx / FX, by / FY, bz / FZ, bvx / BVEL, bvy / BVEL, bvz / BVEL, bax / BANG, bay / BANG, baz / BANG)
		local relx, rely, relz = bx - px, by - py, bz - pz
		put(relx / DIST, rely / DIST, relz / DIST)
		lx, ly, lz = loc(relx, rely, relz) put(lx / DIST, ly / DIST, lz / DIST)
		local rvx, rvy, rvz = bvx - vx, bvy - vy, bvz - vz
		put(rvx / VEL, rvy / VEL, rvz / VEL)
		lx, ly, lz = loc(rvx, rvy, rvz) put(lx / VEL, ly / VEL, lz / VEL)
		put(math.sqrt(relx * relx + rely * rely + relz * relz) / DIST)
		lx, ly, lz = loc(0 - px, 5120 - py, 321 - pz) put(lx / DIST, ly / DIST, lz / DIST)
		lx, ly, lz = loc(0 - px, -5120 - py, 321 - pz) put(lx / DIST, ly / DIST, lz / DIST)
		-- pads (canonical order)
		local map = mapPads(w, invert)
		for k = 1, 34 do local p = w.pads.pads[map[k]] put(p and p.isActive and 1 or 0) end
		for k = 1, 34 do
			local p = w.pads.pads[map[k]]
			local t = 0
			if p and not p.isActive then
				local cd = tonumber(p.cooldown) or 0
				if cd > COOLDOWN[k] + 0.5 then cd /= 120 end -- ticks, if the game counts in ticks
				t = math.clamp(cd, 0, COOLDOWN[k])
			end
			put(t / 10)
		end
		for k = 1, 8 do put(prev[k]) end
		local dists = {}
		for k = 1, 34 do
			local dx, dy, dz = PADS[k][1] - px, PADS[k][2] - py, PADZ[k] - pz
			lx, ly, lz = loc(dx, dy, dz) put(lx / DIST, ly / DIST, lz / DIST)
			dists[k] = math.sqrt(dx * dx + dy * dy + dz * dz) / DIST
		end
		for k = 1, 34 do put(dists[k]) end
		-- ball path at 0.5 / 1 / 1.5 / 2 s (closed form, as flyguy's ball_path)
		local path = {}
		for _, t in {0.5, 1, 1.5, 2} do
			local fct = (1 - math.exp(-DRAG * t)) / DRAG
			local qx = fold(bx + bvx * fct, FX - BALL_R)
			local qy = fold(by + bvy * fct, FY - BALL_R)
			local z0 = math.max(bz, BALL_R)
			local tb = (bvz + math.sqrt(bvz * bvz + 2 * GRAV * (z0 - BALL_R))) / GRAV
			local qz
			if t < tb then qz = z0 + bvz * t - 0.5 * GRAV * t * t
			else
				local reb, s = -REST * (bvz - GRAV * tb), t - tb
				qz = BALL_R + reb * s - 0.5 * GRAV * s * s
			end
			qz = math.clamp(qz, BALL_R, FZ - BALL_R)
			table.insert(path, {qx, qy, qz})
		end
		for _, q in path do put(q[1] / FX, q[2] / FY, q[3] / FZ) end
		for _, q in path do lx, ly, lz = loc(q[1] - px, q[2] - py, q[3] - pz) put(lx / DIST, ly / DIST, lz / DIST) end
		assert(i == 297, "flyguy observation layout is off: " .. i)
		-- 5 other-car slots x 44. Free Play has no other cars; flyguy never trained alone, so by default it sees
		-- an optional "ghost" keeper in the far goal (Fly.ghost = true). Tested: it makes flyguy dribble, not shoot (4 goals in 43 s vs 14 in 75 s), so it is off.
		if Fly.ghost then
			local gx, gy, gz = 0, 5000, 17
			local orx, ory, orz = gx - px, gy - py, gz - pz
			local ovx, ovy, ovz = -vx, -vy, -vz
			put(1, 0, orx / DIST, ory / DIST, orz / DIST)
			lx, ly, lz = loc(orx, ory, orz) put(lx / DIST, ly / DIST, lz / DIST)
			put(ovx / VEL, ovy / VEL, ovz / VEL)
			lx, ly, lz = loc(ovx, ovy, ovz) put(lx / VEL, ly / VEL, lz / VEL)
			put(0, 0, 0, 0, -1, 0, 0, 0, 1, 0.33, 1, 0, 0, 0)
			put(math.sqrt(orx * orx + ory * ory + orz * orz) / DIST)
			local obx, oby, obz = bx - gx, by - gy, bz - gz
			put(obx / DIST, oby / DIST, obz / DIST, math.sqrt(obx * obx + oby * oby + obz * obz) / DIST)
			for _ = 1, 11 do put(0) end
			assert(i == 341)
		end
		return x
	end

	function Fly.decide(w, prev, invert, beta, pause)
		local obs = Fly.observe(w, prev, invert)
		local logits = Fly.forward(obs, pause)
		local idx = Nexto.pick(logits, beta)
		local mx, sum = -math.huge, 0
		for i = 1, 90 do if logits[i] > mx then mx = logits[i] end end
		for i = 1, 90 do sum += math.exp(logits[i] - mx) end
		return {action = ACTIONS[idx], index = idx, confidence = math.exp(logits[idx] - mx) / sum,
			logits = logits, names = nil, attn = nil, entities = 0, firing = Fly.lastFiring, steps = Fly.lastSteps}
	end

	return Fly
end

end
MODULES['chaser'] = function(...)
--[[ Baseline for the paper: a hand-written ball chaser, no learning. It drives at a point just
     behind the ball on the line to the goal it attacks, boosts when lined up, and powerslides on
     sharp turns. It has no jumps, flips or aerials. ]]
local Chaser = {Name = "Ball chaser (scripted)"}

function Chaser.decide(w, prev, invert)
	local b, ball = w.car.body, w.ball.body
	local goal = Vector3.new(0, invert and -5120 or 5120, 0)
	local bp = ball.pos
	local flat = Vector3.new(bp.X, bp.Y, 0)
	local toGoal = (goal - flat)
	toGoal = toGoal.Magnitude > 1 and toGoal.Unit or Vector3.new(0, 1, 0)
	local target = flat - toGoal * 140
	local to = target - b.pos
	local ang = math.atan2(to:Dot(b.right), to:Dot(b.fwd)) -- + = target is to the right
	local steer = math.clamp(ang * 2.5, -1, 1)
	local boost = (math.abs(ang) < 0.3 and b.vel.Magnitude < 2250 and w.car.isOnGround) and 1 or 0
	local hb = math.abs(ang) > 1.9 and 1 or 0
	return {action = {1, steer, 0, steer, 0, 0, boost, hb}, index = (boost * 2 + hb) + 1, confidence = 1,
		names = nil, attn = nil, entities = 0}
end

return Chaser

end
MODULES['turbo'] = function(...)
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

end
return (function(...)
--[[ Nightline Research: Turbo Soccer
     Free and open source. Lets two famous Rocket League AIs, Nexto and Necto, drive your car in
     Turbo Soccer's Free Play. The neural networks run entirely in Luau on your own computer:
     no servers, no key. Offline modes only; it switches itself off anywhere else.

     Nexto and Necto are by Rolv-Arild and contributors (github.com/Rolv-Arild/Necto), released
     under CC BY-NC-SA 4.0. This script is released under the same license. ]]
local MODULES = ... or getgenv().NightlineModules -- the build fills this in; dev runs read src/
local VERSION = "1.2"
local SITE = getgenv().NightlineSite or "https://etherealhub.cc"
local DEV = getgenv().NightlineDev
local Http = game:GetService("HttpService")
local RunService = game:GetService("RunService")
local Players = game:GetService("Players")

if getgenv().NightlineResearch then pcall(getgenv().NightlineResearch.unload) end
local App = {}
getgenv().NightlineResearch = App

local function folder(p) if not isfolder(p) then makefolder(p) end end
folder("Nightline") folder("Nightline/research") folder("Nightline/cache")

local function module(name)
	if MODULES and MODULES[name] then return MODULES[name] end
	return assert(loadstring(readfile("Nightline/src/" .. name .. ".lua"), "@" .. name))
end

-- Weights: ~35 MB (flyguy), ~2.4 MB (Nexto) and ~0.9 MB (Necto) of base64. Downloaded once, then cached.
local function weights(name)
	if DEV then return readfile("Nightline/build/" .. name .. "_weights.txt") end
	local path = "Nightline/cache/" .. name .. "-v1.txt"
	if isfile(path) then return readfile(path) end
	-- The site serves files up to 25 MB, so the big one comes in parts.
	local PARTS = {flyguy = 3}
	local data
	if PARTS[name] then
		local chunks = {}
		for i = 1, PARTS[name] do
			chunks[i] = game:HttpGet(("%s/research/turbo-soccer/%s-v1.part%d.txt"):format(SITE, name, i))
		end
		data = table.concat(chunks)
	else
		data = game:HttpGet(SITE .. "/research/turbo-soccer/" .. name .. "-v1.txt")
	end
	assert(#data > 100000, "Could not download the " .. name .. " weights")
	writefile(path, data)
	return data
end

local Library
do
	local src = DEV and isfile("VXNQR/lib/Nightline.lua") and readfile("VXNQR/lib/Nightline.lua") or game:HttpGet(SITE .. "/lib/Nightline.lua")
	if setthreadidentity then pcall(setthreadidentity, 8) end
	Library = assert(loadstring(src, "@Nightline"))()
end
local Options, Toggles = Library.Options, Library.Toggles
local function say(t) Library:Notify({Title = "Nightline Research", Description = t, Time = 5}) end

local Nexto = module("nexto")()
local Turbo = module("turbo")()
local Chaser = module("chaser")()
local Necto
local BRAINS = {}
local BRAIN_NAMES = {"flyguy", "Nexto", "Necto", "Ball chaser (scripted)"}
local Fly
local function brain(name)
	if BRAINS[name] then return BRAINS[name] end
	if name == "Nexto" then
		say("Loading Nexto (first time downloads 2.4 MB)...")
		Nexto.load(weights("nexto"))
		BRAINS.Nexto = Nexto
	elseif name == "flyguy" then
		say("Loading flyguy (first time downloads 35 MB, then it is cached)...")
		Fly = Fly or module("flyguy")()(Nexto)
		Fly.load(weights("flyguy"))
		BRAINS.flyguy = Fly
	elseif name == "Necto" then
		say("Loading Necto...")
		Necto = Necto or module("necto")()(Nexto)
		Necto.load(weights("necto"))
		BRAINS.Necto = Necto
	else
		BRAINS[name] = Chaser
	end
	return BRAINS[name]
end

local D = Turbo.driver({})
App.driver = D

---------------------------------------------------------------------------------------------------
-- Window
local viewport = workspace.CurrentCamera.ViewportSize
local width, height = math.min(780, viewport.X - 40), math.min(520, viewport.Y - 60)
local Window = Library:CreateWindow({Title = "Nightline Research", Footer = "Turbo Soccer  ·  v" .. VERSION .. "  ·  RightShift to hide",
	Center = true, AutoShow = true, Resizable = true, Size = UDim2.fromOffset(width, height), NotifySide = "Right", ShowCustomCursor = false})
local Tabs = {
	Drive = Window:AddTab("Drive", "zap"),
	Research = Window:AddTab("Research", "flask-conical"),
	About = Window:AddTab("About", "book-open"),
}

-- Drive tab ---------------------------------------------------------------------------------------
local drive = Tabs.Drive:AddGroupbox({Name = "AI driver", Side = "Left"})
drive:AddLabel("Pick an AI and let it drive. It only works in Free Play and training, and turns off by itself anywhere else.", true)
local driveToggle = drive:AddToggle("AIDrive", {Text = "Let the AI drive", Default = false})
drive:AddLabel("Shortcut"):AddKeyPicker("AIDriveKey", {Default = "F", Mode = "Toggle", SyncToggleState = true, Text = "Let the AI drive"})
drive:AddDropdown("Brain", {Text = "AI", Values = BRAIN_NAMES, Default = "flyguy", Multi = false,
	Tooltip = "flyguy: a network wired like a fruit fly brain, the strongest here. Nexto and Necto: famous Rocket League bots. Ball chaser: hand-written, for comparison."})
drive:AddSlider("Randomness", {Text = "Randomness", Default = 0, Min = 0, Max = 90, Rounding = 0, Suffix = "%",
	Tooltip = "0% always picks the action the AI likes best, like in its matches. Higher adds variety."})
drive:AddDropdown("Side", {Text = "Attack", Values = {"Orange goal (normal)", "Blue goal"}, Default = "Orange goal (normal)", Multi = false})
local statusLabel = drive:AddLabel("Off", true)

local think = Tabs.Drive:AddGroupbox({Name = "What it is thinking", Side = "Right"})
local actionLabel = think:AddLabel("Action: -", true)
local confLabel = think:AddLabel("Sure of it: -", true)
local lookLabel = think:AddLabel("Looking at: -", true)
think:AddToggle("ShowLines", {Text = "Show what it looks at", Default = true,
	Tooltip = "Draws lines from your car to the three things the AI pays most attention to."})
think:AddLabel("Nexto and Necto use attention: before every decision they score each object on the field (you, the ball, all 34 boost pads) and mostly look at the top few.", true)

local perf = Tabs.Drive:AddGroupbox({Name = "Speed", Side = "Right"})
perf:AddSlider("Budget", {Text = "Work per frame", Default = 8, Min = 2, Max = 40, Rounding = 0, Suffix = " ms",
	Tooltip = "The least work done per frame. Each Nexto decision is about 13 ms of Luau (Necto 10). It is split across frames so the game stays smooth."})
perf:AddToggle("AutoBudget", {Text = "On-time reactions", Default = true,
	Tooltip = "Spends more of each frame when needed so every decision is ready within 1/15 s, the reaction time the AIs were trained with. Late decisions are why they get faked and miss aerials. Costs some FPS on slow PCs."})
perf:AddToggle("Kickoffs", {Text = "Nexto speed-flip kickoffs (matches)", Default = true,
	Tooltip = "Nexto's own scripted kickoff from its RLBot version."})
perf:AddToggle("Lockstep", {Text = "Wait for the AI (slow motion)", Default = true,
	Tooltip = "The game pauses until each decision is ready, so the AI plays exactly as it was trained. flyguy needs this: at full speed it only gets a quarter of its decisions in and plays badly."})
local perfLabel = perf:AddLabel("-", true)

-- Research tab ------------------------------------------------------------------------------------
local run = Tabs.Research:AddGroupbox({Name = "This run", Side = "Left"})
local runLabel = run:AddLabel("No data yet. Turn the AI on.", true)
run:AddButton({Text = "Start a new run", Func = function() D.resetStats() say("Stats cleared") end})
local function saveRun(tag)
	local s = D.summary()
	if not s then say("Nothing to save yet") return end
	s.events = D.stats.events
	s.version, s.placeVersion, s.savedAt = VERSION, game.PlaceVersion, os.time()
	local name = ("Nightline/research/%s_%s_%d.json"):format(tag or "run", s.brain:gsub("%W", ""), os.time())
	writefile(name, Http:JSONEncode(s))
	return name
end
run:AddButton({Text = "Save run to file", Func = function() local n = saveRun() if n then say("Saved " .. n) end end})
run:AddButton({Text = "Copy summary", Func = function()
	local s = D.summary()
	if s and setclipboard then s.events = nil setclipboard(Http:JSONEncode(s)) say("Copied") end
end})

local bench = Tabs.Research:AddGroupbox({Name = "Benchmark", Side = "Right"})
bench:AddLabel("Lets each AI drive for the same time, one after another, and saves a report you can compare. Stay in Free Play while it runs.", true)
bench:AddSlider("BenchSecs", {Text = "Time per AI", Default = 120, Min = 30, Max = 600, Rounding = 0, Suffix = " s"})
local benchLabel = bench:AddLabel("Not running", true)
local benching = false
bench:AddButton({Text = "Run benchmark", Primary = true, Func = function()
	if benching then benching = false return end
	if not Turbo.isOffline() then say("Go to Free Play first") return end
	benching = true
	task.spawn(function()
		local report, keep = {}, Options.Brain.Value
		for _, name in BRAIN_NAMES do
			if not benching then break end
			Options.Brain:SetValue(name)
			D.resetStats()
			Toggles.AIDrive:SetValue(true)
			local secs = Options.BenchSecs.Value
			while benching and D.stats.ticks < secs * 120 do
				if not D.on then benching = false break end
				benchLabel:SetText(("%s: %d / %d s"):format(name, D.stats.ticks // 120, secs))
				task.wait(0.5)
			end
			local s = D.summary()
			if s then s.events = D.stats.events table.insert(report, s) end
			Toggles.AIDrive:SetValue(false)
			task.wait(1)
		end
		Options.Brain:SetValue(keep)
		if #report > 0 then
			local file = ("Nightline/research/benchmark_%d.json"):format(os.time())
			writefile(file, Http:JSONEncode({version = VERSION, placeVersion = game.PlaceVersion, trials = report}))
			local lines = {}
			for _, s in report do table.insert(lines, ("%s: %d goals, %d shots, %d touches"):format(s.brain, s.goals, s.shots, s.touches)) end
			benchLabel:SetText(table.concat(lines, "\n") .. "\nSaved " .. file)
			say("Benchmark done")
		else
			benchLabel:SetText("Stopped")
		end
		benching = false
	end)
end})

-- About tab ---------------------------------------------------------------------------------------
local about = Tabs.About:AddGroupbox({Name = "Nightline Research", Side = "Left"})
about:AddLabel("Turbo Soccer's Free Play runs its own physics on your computer, and it uses Rocket League's numbers: the same car speed, ball size, boost pads and jump timings. So AIs trained in Rocket League can read it.", true)
about:AddLabel("This script feeds the game's state to the real flyguy, Nexto and Necto networks, rebuilt in Luau, and sends their choice to your car 15 times a second. Nothing runs on a server.", true)
about:AddLabel("Free and open source. Read the paper and the code at etherealhub.cc/research.", true)
local credits = Tabs.About:AddGroupbox({Name = "Credits", Side = "Right"})
credits:AddLabel("flyguy: adventure-gpt, github.com/adventure-gpt/flyguy (MIT). Its wiring is the Janelia FlyEM male fruit fly connectome (CC BY 4.0).", true)
credits:AddLabel("Nexto and Necto: Rolv-Arild and contributors, github.com/Rolv-Arild/Necto. License: CC BY-NC-SA 4.0 (free, no commercial use, share alike).", true)
credits:AddLabel("Luau port, Turbo Soccer bridge and research: Nightline Research.", true)
credits:AddLabel("Turbo Soccer is not made by or linked to Nightline. It drives in Free Play, and in matches only inside a private server where everyone else is your friend.", true)

---------------------------------------------------------------------------------------------------
-- Wiring
local function applyOptions()
	D.beta = 1 - (Options.Randomness.Value / 100)
	D.offlineInvert = Options.Side.Value == "Blue goal"
	if not D.matchMode then D.invert = D.offlineInvert end
	D.budget = Options.Budget.Value / 1000
	D.lockstep = Toggles.Lockstep.Value
	D.autoBudget = Toggles.AutoBudget.Value
	D.kickoffs = Toggles.Kickoffs.Value
end
Toggles.Lockstep:OnChanged(applyOptions)
Toggles.AutoBudget:OnChanged(applyOptions)
Toggles.Kickoffs:OnChanged(applyOptions)
for _, k in {"Randomness", "Side", "Budget"} do Options[k]:OnChanged(applyOptions) end
applyOptions()

Options.Brain:OnChanged(function(v)
	local ok, b = pcall(brain, v)
	if not ok then say("Could not load " .. tostring(v) .. ": " .. tostring(b)) return end
	D.setBrain(b)
	D.resetStats()
end)

driveToggle:OnChanged(function(v)
	if v then
		if not D.brain then
			local ok, b = pcall(brain, Options.Brain.Value)
			if not ok then say(tostring(b)) Toggles.AIDrive:SetValue(false) return end
			D.setBrain(b)
		end
		local ok, why = D.setOn(true)
		if not ok then say(why) task.defer(function() Toggles.AIDrive:SetValue(false) end) end
	else
		D.setOn(false)
	end
end)

local SAY = {[1] = "forward", [-1] = "reverse"}
local function describe(a, onGround)
	local parts = {}
	if a[7] > 0 then table.insert(parts, "boost") elseif SAY[a[1]] then table.insert(parts, SAY[a[1]]) end
	if onGround then
		if a[2] ~= 0 then table.insert(parts, a[2] > 0 and "turn right" or "turn left") end
	else
		if a[3] ~= 0 then table.insert(parts, a[3] > 0 and "nose down" or "nose up") end
		if a[4] ~= 0 then table.insert(parts, a[4] > 0 and "yaw right" or "yaw left") end
		if a[5] ~= 0 then table.insert(parts, a[5] > 0 and "roll right" or "roll left") end
	end
	if a[6] > 0 then table.insert(parts, onGround and "jump" or "flip / jump") end
	if a[8] > 0 then table.insert(parts, "powerslide") end
	return #parts > 0 and table.concat(parts, ", ") or "coast"
end

-- Attention lines (screen-space Drawing lines from the car to the top 3 things).
local lines = {}
local hasDrawing = typeof(Drawing) == "table" or type(Drawing) == "table"
if hasDrawing then
	for i = 1, 3 do
		local l = Drawing.new("Line")
		l.Thickness, l.Visible = 3 - (i - 1) * 0.8, false
		l.Color = Color3.fromRGB(255, 255, 255)
		l.Transparency = 1 - (i - 1) * 0.25
		lines[i] = l
	end
end
local function studs(v) return Vector3.new(v.X / 10, v.Z / 10, v.Y / 10) end
local function entityPos(w, name)
	if name == "you" then return w.car.body.pos end
	if name == "ball" then return w.ball.body.pos end
	if name == "opponent" or name == "teammate" then
		local list = w[name == "opponent" and "opponents" or "teammates"]
		local c = list and list[1]
		return c and c.body.pos
	end
	local i = tonumber(name:match("(%d+)$"))
	local p = i and w.pads.pads[i]
	return p and p.pos
end

local top = {}
local function topAttention(res)
	table.clear(top)
	if not (res and res.attn and res.names) then return top end
	for j, n in res.names do if n ~= "you" then table.insert(top, {n, res.attn[j]}) end end
	table.sort(top, function(a, b) return a[2] > b[2] end)
	return top
end

local renderConn = RunService.RenderStepped:Connect(function()
	local w, res = D.world(), D.last
	local show = hasDrawing and D.on and Toggles.ShowLines.Value and w and res and res.names
	local cam = workspace.CurrentCamera
	for i = 1, #lines do
		local l, t = lines[i], show and top[i]
		local p = t and entityPos(w, t[1])
		if p then
			local a, onA = cam:WorldToViewportPoint(studs(w.car.body.pos))
			local b, onB = cam:WorldToViewportPoint(studs(p))
			l.From, l.To, l.Visible = Vector2.new(a.X, a.Y), Vector2.new(b.X, b.Y), (onA or onB) and a.Z > 0 and b.Z > 0
		else
			l.Visible = false
		end
	end
end)

D.onDecision = function() topAttention(D.last) end

local alive = true
task.spawn(function()
	while alive do
		task.wait(0.25)
		local res, w = D.last, D.world()
		if D.on then
			if D.waiting then
				statusLabel:SetText("On, waiting for the next match or Free Play")
			elseif D.matchMode then
				statusLabel:SetText(("Driving with %s  ·  match, %s team"):format(D.brain.Name, D.invert and "orange" or "blue"))
			else
				statusLabel:SetText(("Driving with %s  ·  mode: %s"):format(D.brain.Name, Turbo.mode()))
			end
		elseif D.blocked then
			statusLabel:SetText(D.blocked)
			if Toggles.AIDrive.Value then Toggles.AIDrive:SetValue(false) end
			D.blocked = nil
		else
			statusLabel:SetText("Off  ·  mode: " .. (Turbo.mode() ~= "" and Turbo.mode() or "-"))
		end
		if res and w then
			actionLabel:SetText("Action: " .. describe(res.action, w.car.isOnGround))
			confLabel:SetText(("Sure of it: %d%%"):format(math.floor((res.confidence or 0) * 100 + 0.5)))
			if #top > 0 then
				local parts = {}
				for i = 1, math.min(3, #top) do table.insert(parts, ("%s %d%%"):format(top[i][1], math.floor(top[i][2] * 100 + 0.5))) end
				lookLabel:SetText("Looking at: " .. table.concat(parts, ", "))
			else
				if res.firing then
					lookLabel:SetText(("Fly neurons firing: %d of 102,367 (%d connections used)"):format(res.firing, res.steps or 0))
				else
					lookLabel:SetText("Looking at: (this AI has no attention, it is hand-written)")
				end
			end
		end
		local s = D.summary()
		if s then
			perfLabel:SetText(("%.0f ms per decision, %.1f decisions a second, reacts %.0f ms after it looks"):format(s.inferMsAvg, s.decisionsPerSec, s.latencyMsAvg))
			runLabel:SetText(("%s, %d s of play\nGoals: %d   Shots: %d   Touches: %d\nTouches a minute: %.1f\nAverage speed: %.0f   Average distance to ball: %.0f\nIn the air: %.0f%%   Boosting: %.0f%%   Supersonic: %.0f%%"):format(
				s.brain, s.seconds, s.goals, s.shots, s.touches, s.touchesPerMin, s.avgSpeed, s.avgBallDist, s.airPct, s.boostPct, s.supersonicPct))
		end
	end
end)

function App.unload()
	alive = false
	benching = false
	pcall(function() renderConn:Disconnect() end)
	for _, l in lines do pcall(function() l:Remove() end) end
	pcall(D.destroy)
	if getgenv().NightlineResearch == App then getgenv().NightlineResearch = nil end
end
Library:OnUnload(App.unload)

say("Ready. Go to Free Play, or a match in a private server with friends, and press F to let the AI drive.")

end)(MODULES)
