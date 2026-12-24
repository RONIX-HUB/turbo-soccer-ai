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
