--!strict

local COLLECT_SFX: number = tethys.audio.cue_id("assets/audio/collect.wav")
local GOAL_SFX: number = tethys.audio.cue_id("assets/audio/goal.wav")

local PICKUP_RADIUS_X: number = 0.75
local PICKUP_RADIUS_Y: number = 0.85
local GOAL_RADIUS_X: number = 0.85
local GOAL_RADIUS_Y: number = 1.25

local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
	local is_paused: boolean = false

	world:query({ "GameState" }, function(batch)
		if batch.count == 0 then
			return
		end
		local gs_buf: buffer = batch.GameState.buffer
		local paused_off: number = batch.GameState.offsets.paused
		local shards_off: number = batch.GameState.offsets.shards_collected
		local total_off: number = batch.GameState.offsets.shards_total
		local complete_off: number = batch.GameState.offsets.objective_complete
		local init_off: number = batch.GameState.offsets.hud_initialized
		local last_shards_off: number = batch.GameState.offsets.last_hud_shards
		local last_complete_off: number = batch.GameState.offsets.last_hud_complete

		is_paused = buffer.readu8(gs_buf, paused_off) ~= 0
		if is_paused then
			return
		end

		local hud_init: number = buffer.readu8(gs_buf, init_off)
		if hud_init == 0 then
			local shards: number = buffer.readu32(gs_buf, shards_off)
			local total: number = buffer.readu32(gs_buf, total_off)
			local complete: number = buffer.readu8(gs_buf, complete_off)
			cmd:set_ui_text("hud_score_text", string.format("Shards: %d/%d", shards, total))
			cmd:set_ui_text("hud_status_text", "Objective: Reach the Beacon")
			buffer.writeu8(gs_buf, init_off, 1)
			buffer.writeu32(gs_buf, last_shards_off, shards)
			buffer.writeu8(gs_buf, last_complete_off, complete)
		end
	end)

	if is_paused then
		return
	end

	local has_hero: boolean = false
	local hero_x: number = 0.0
	local hero_y: number = 0.0

	world:query({ "Transform3D", "PlayerState" }, function(batch)
		if batch.count > 0 then
			local tf_buf: buffer = batch.Transform3D.buffer
			hero_x = buffer.readf32(tf_buf, batch.Transform3D.offsets.pos_x)
			hero_y = buffer.readf32(tf_buf, batch.Transform3D.offsets.pos_y)
			has_hero = true
		end
	end)

	if not has_hero then
		return
	end

	local collected_delta: number = 0
	world:query({ "Transform3D", "Collectible" }, function(batch)
		local tf_buf: buffer = batch.Transform3D.buffer
		local tf_stride: number = batch.Transform3D.stride
		local px_off: number = batch.Transform3D.offsets.pos_x
		local py_off: number = batch.Transform3D.offsets.pos_y
		local pz_off: number = batch.Transform3D.offsets.pos_z

		local col_buf: buffer = batch.Collectible.buffer
		local col_stride: number = batch.Collectible.stride
		local collected_off: number = batch.Collectible.offsets.collected
		local value_off: number = batch.Collectible.offsets.value

		local entities_buf: buffer = batch.entities

		for i = 0, batch.count - 1 do
			local col_base: number = i * col_stride
			if buffer.readu8(col_buf, col_base + collected_off) == 0 then
				local tf_base: number = i * tf_stride
				local sx: number = buffer.readf32(tf_buf, tf_base + px_off)
				local sy: number = buffer.readf32(tf_buf, tf_base + py_off)
				if math.abs(hero_x - sx) <= PICKUP_RADIUS_X and math.abs(hero_y - sy) <= PICKUP_RADIUS_Y then
					local sz: number = buffer.readf32(tf_buf, tf_base + pz_off)
					local val: number = buffer.readu32(col_buf, col_base + value_off)
					buffer.writeu8(col_buf, col_base + collected_off, 1)
					collected_delta += val
					local e_idx: number = buffer.readu32(entities_buf, i * 8)
					local e_gen: number = buffer.readu32(entities_buf, i * 8 + 4)
					cmd:despawn(e_idx, e_gen)
					cmd:emit_audio(COLLECT_SFX, sx, sy, sz)
				end
			end
		end
	end)

	local reached_goal_now: boolean = false
	world:query({ "Transform3D", "GoalState" }, function(batch)
		local tf_buf: buffer = batch.Transform3D.buffer
		local tf_stride: number = batch.Transform3D.stride
		local px_off: number = batch.Transform3D.offsets.pos_x
		local py_off: number = batch.Transform3D.offsets.pos_y
		local pz_off: number = batch.Transform3D.offsets.pos_z

		local goal_buf: buffer = batch.GoalState.buffer
		local goal_stride: number = batch.GoalState.stride
		local reached_off: number = batch.GoalState.offsets.reached

		for i = 0, batch.count - 1 do
			local goal_base: number = i * goal_stride
			if buffer.readu8(goal_buf, goal_base + reached_off) == 0 then
				local tf_base: number = i * tf_stride
				local gx: number = buffer.readf32(tf_buf, tf_base + px_off)
				local gy: number = buffer.readf32(tf_buf, tf_base + py_off)
				if math.abs(hero_x - gx) <= GOAL_RADIUS_X and math.abs(hero_y - gy) <= GOAL_RADIUS_Y then
					local gz: number = buffer.readf32(tf_buf, tf_base + pz_off)
					buffer.writeu8(goal_buf, goal_base + reached_off, 1)
					reached_goal_now = true
					cmd:emit_audio(GOAL_SFX, gx, gy, gz)
				end
			end
		end
	end)

	if collected_delta == 0 and not reached_goal_now then
		return
	end

	world:query({ "GameState" }, function(batch)
		if batch.count == 0 then
			return
		end
		local gs_buf: buffer = batch.GameState.buffer
		local shards_off: number = batch.GameState.offsets.shards_collected
		local total_off: number = batch.GameState.offsets.shards_total
		local complete_off: number = batch.GameState.offsets.objective_complete
		local last_shards_off: number = batch.GameState.offsets.last_hud_shards
		local last_complete_off: number = batch.GameState.offsets.last_hud_complete

		local shards: number = buffer.readu32(gs_buf, shards_off) + collected_delta
		local total: number = buffer.readu32(gs_buf, total_off)
		buffer.writeu32(gs_buf, shards_off, shards)

		local complete: number = buffer.readu8(gs_buf, complete_off)
		if reached_goal_now then
			complete = 1
			buffer.writeu8(gs_buf, complete_off, 1)
		end

		local last_shards: number = buffer.readu32(gs_buf, last_shards_off)
		if shards ~= last_shards then
			cmd:set_ui_text("hud_score_text", string.format("Shards: %d/%d", shards, total))
			buffer.writeu32(gs_buf, last_shards_off, shards)
		end

		local last_complete: number = buffer.readu8(gs_buf, last_complete_off)
		if complete ~= last_complete then
			cmd:set_ui_text("hud_status_text", "Objective: Beacon Reached!")
			buffer.writeu8(gs_buf, last_complete_off, complete)
		end
	end)
end

return M
