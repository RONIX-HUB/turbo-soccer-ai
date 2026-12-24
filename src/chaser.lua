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
