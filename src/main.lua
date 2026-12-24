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
