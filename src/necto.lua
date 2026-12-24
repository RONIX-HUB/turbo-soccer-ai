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
