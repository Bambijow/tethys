--!strict

local HIT_SFX: number = tethys.audio.cue_id("assets/audio/hit.wav")
local GOAL_SFX: number = tethys.audio.cue_id("assets/audio/goal.wav")

local STRIKE_RADIUS: number = 2.2
local GOAL_RADIUS: number = 1.8

local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
	local is_paused: boolean = false
	local cur_cleared: number = 0
	local total_crystals: number = 2

	world:query({ "GameState" }, function(batch)
		if batch.count == 0 then
			return
		end
		local gs_buf: buffer = batch.GameState.buffer
		local paused_off: number = batch.GameState.offsets.paused
		local cleared_off: number = batch.GameState.offsets.crystals_cleared
		local total_off: number = batch.GameState.offsets.crystals_total
		local goal_off: number = batch.GameState.offsets.goal_reached
		local init_off: number = batch.GameState.offsets.hud_initialized
		local last_crystals_off: number = batch.GameState.offsets.last_hud_crystals
		local last_goal_off: number = batch.GameState.offsets.last_hud_goal

		is_paused = buffer.readu8(gs_buf, paused_off) ~= 0
		if is_paused then
			return
		end

		cur_cleared = buffer.readu32(gs_buf, cleared_off)
		total_crystals = buffer.readu32(gs_buf, total_off)

		local hud_init: number = buffer.readu8(gs_buf, init_off)
		if hud_init == 0 then
			local goal_val: number = buffer.readu8(gs_buf, goal_off)
			cmd:set_ui_text("hud_crystals_text", string.format("Crystals: %d/%d", cur_cleared, total_crystals))
			cmd:set_ui_text("hud_status_text", "Objective: Shatter Crystals & Enter Sanctum")
			buffer.writeu8(gs_buf, init_off, 1)
			buffer.writeu32(gs_buf, last_crystals_off, cur_cleared)
			buffer.writeu8(gs_buf, last_goal_off, goal_val)
		end
	end)

	if is_paused then
		return
	end

	local has_hero: boolean = false
	local hero_x: number = 0.0
	local hero_y: number = 0.0
	local hero_z: number = 0.0
	local attacking: boolean = false

	world:query({ "Transform3D", "PlayerState" }, function(batch)
		if batch.count > 0 then
			local tf_buf: buffer = batch.Transform3D.buffer
			local ps_buf: buffer = batch.PlayerState.buffer
			hero_x = buffer.readf32(tf_buf, batch.Transform3D.offsets.pos_x)
			hero_y = buffer.readf32(tf_buf, batch.Transform3D.offsets.pos_y)
			hero_z = buffer.readf32(tf_buf, batch.Transform3D.offsets.pos_z)
			local atk_rem: number = buffer.readu16(ps_buf, batch.PlayerState.offsets.attack_ticks_remaining)
			attacking = atk_rem > 0
			has_hero = true
		end
	end)

	if not has_hero then
		return
	end

	local current_tick: number = tethys.tick()
	local crystals_delta: number = 0

	if attacking then
		world:query({ "Transform3D", "CrystalTarget", "PointLight" }, function(batch)
			local tf_buf: buffer = batch.Transform3D.buffer
			local tf_stride: number = batch.Transform3D.stride
			local px_off: number = batch.Transform3D.offsets.pos_x
			local py_off: number = batch.Transform3D.offsets.pos_y
			local pz_off: number = batch.Transform3D.offsets.pos_z
			local sx_off: number = batch.Transform3D.offsets.scale_x
			local sy_off: number = batch.Transform3D.offsets.scale_y
			local sz_off: number = batch.Transform3D.offsets.scale_z

			local ct_buf: buffer = batch.CrystalTarget.buffer
			local ct_stride: number = batch.CrystalTarget.stride
			local active_off: number = batch.CrystalTarget.offsets.active
			local tick_off: number = batch.CrystalTarget.offsets.shattered_tick

			local pl_buf: buffer = batch.PointLight.buffer
			local pl_stride: number = batch.PointLight.stride
			local int_off: number = batch.PointLight.offsets.intensity
			local pl_flags_off: number = batch.PointLight.offsets.flags

			for i = 0, batch.count - 1 do
				local ct_base: number = i * ct_stride
				if buffer.readu8(ct_buf, ct_base + active_off) ~= 0 then
					local tf_base: number = i * tf_stride
					local cx: number = buffer.readf32(tf_buf, tf_base + px_off)
					local cy: number = buffer.readf32(tf_buf, tf_base + py_off)
					local cz: number = buffer.readf32(tf_buf, tf_base + pz_off)
					local dx: number = hero_x - cx
					local dy: number = hero_y - cy
					local dz: number = hero_z - cz
					local dist: number = math.sqrt(dx * dx + dy * dy + dz * dz)

					if dist <= STRIKE_RADIUS then
						buffer.writeu8(ct_buf, ct_base + active_off, 0)
						buffer.writeu32(ct_buf, ct_base + tick_off, current_tick)

						-- Collapse visual crystal and disable its PointLight.
						buffer.writef32(tf_buf, tf_base + py_off, -0.35)
						buffer.writef32(tf_buf, tf_base + sx_off, 0.2)
						buffer.writef32(tf_buf, tf_base + sy_off, 0.2)
						buffer.writef32(tf_buf, tf_base + sz_off, 0.2)

						local pl_base: number = i * pl_stride
						buffer.writef32(pl_buf, pl_base + int_off, 0.0)
						buffer.writeu32(pl_buf, pl_base + pl_flags_off, 0)

						cmd:emit_audio(HIT_SFX, cx, cy, cz)
						crystals_delta += 1
					end
				end
			end
		end)
	end

	local next_cleared: number = cur_cleared + crystals_delta
	local reached_goal_now: boolean = false

	if next_cleared >= total_crystals then
		world:query({ "Transform3D", "GoalBeacon", "PointLight" }, function(batch)
			local tf_buf: buffer = batch.Transform3D.buffer
			local tf_stride: number = batch.Transform3D.stride
			local px_off: number = batch.Transform3D.offsets.pos_x
			local py_off: number = batch.Transform3D.offsets.pos_y
			local pz_off: number = batch.Transform3D.offsets.pos_z

			local gb_buf: buffer = batch.GoalBeacon.buffer
			local gb_stride: number = batch.GoalBeacon.stride
			local act_off: number = batch.GoalBeacon.offsets.activated

			local pl_buf: buffer = batch.PointLight.buffer
			local pl_stride: number = batch.PointLight.stride
			local cr_off: number = batch.PointLight.offsets.color_x
			local cg_off: number = batch.PointLight.offsets.color_y
			local cb_off: number = batch.PointLight.offsets.color_z
			local int_off: number = batch.PointLight.offsets.intensity

			for i = 0, batch.count - 1 do
				local gb_base: number = i * gb_stride
				if buffer.readu8(gb_buf, gb_base + act_off) == 0 then
					local tf_base: number = i * tf_stride
					local bx: number = buffer.readf32(tf_buf, tf_base + px_off)
					local by: number = buffer.readf32(tf_buf, tf_base + py_off)
					local bz: number = buffer.readf32(tf_buf, tf_base + pz_off)
					local dx: number = hero_x - bx
					local dy: number = hero_y - by
					local dz: number = hero_z - bz
					local dist: number = math.sqrt(dx * dx + dy * dy + dz * dz)

					if dist <= GOAL_RADIUS then
						buffer.writeu8(gb_buf, gb_base + act_off, 1)
						local pl_base: number = i * pl_stride
						buffer.writef32(pl_buf, pl_base + cr_off, 0.25)
						buffer.writef32(pl_buf, pl_base + cg_off, 1.0)
						buffer.writef32(pl_buf, pl_base + cb_off, 0.65)
						buffer.writef32(pl_buf, pl_base + int_off, 32.0)

						cmd:emit_audio(GOAL_SFX, bx, by, bz)
						reached_goal_now = true
					end
				end
			end
		end)
	end

	if crystals_delta == 0 and not reached_goal_now then
		return
	end

	world:query({ "GameState" }, function(batch)
		if batch.count == 0 then
			return
		end
		local gs_buf: buffer = batch.GameState.buffer
		local cleared_off: number = batch.GameState.offsets.crystals_cleared
		local total_off: number = batch.GameState.offsets.crystals_total
		local goal_off: number = batch.GameState.offsets.goal_reached
		local last_crystals_off: number = batch.GameState.offsets.last_hud_crystals
		local last_goal_off: number = batch.GameState.offsets.last_hud_goal

		local total: number = buffer.readu32(gs_buf, total_off)
		buffer.writeu32(gs_buf, cleared_off, next_cleared)

		local goal_val: number = buffer.readu8(gs_buf, goal_off)
		if reached_goal_now then
			goal_val = 1
			buffer.writeu8(gs_buf, goal_off, 1)
		end

		local last_crystals: number = buffer.readu32(gs_buf, last_crystals_off)
		if next_cleared ~= last_crystals then
			cmd:set_ui_text("hud_crystals_text", string.format("Crystals: %d/%d", next_cleared, total))
			buffer.writeu32(gs_buf, last_crystals_off, next_cleared)
			if next_cleared >= total and goal_val == 0 then
				cmd:set_ui_text("hud_status_text", "Objective: Enter the Sanctum Beacon!")
			end
		end

		local last_goal: number = buffer.readu8(gs_buf, last_goal_off)
		if goal_val ~= last_goal then
			cmd:set_ui_text("hud_status_text", "Objective: Sanctum Cleared!")
			buffer.writeu8(gs_buf, last_goal_off, goal_val)
		end
	end)
end

return M
