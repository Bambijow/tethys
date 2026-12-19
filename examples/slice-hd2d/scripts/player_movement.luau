--!strict

local MOVE_SPEED: number = 5.5
local JUMP_SPEED: number = 10.5
local GRAVITY: number = -24.0
local MAX_FALL_SPEED: number = -20.0
local GROUNDED_FLAG: number = 1

local JUMP_SFX: number = tethys.audio.cue_id("assets/audio/jump.wav")
local CLIP_IDLE: number = tethys.anim.clip_id("idle")
local CLIP_RUN: number = tethys.anim.clip_id("run")
local CLIP_JUMP: number = tethys.anim.clip_id("jump")

local function write_u64_le(buf: buffer, offset: number, value: number): ()
	local lo: number = value % 4294967296
	local hi: number = math.floor(value / 4294967296)
	buffer.writeu32(buf, offset, lo)
	buffer.writeu32(buf, offset + 4, hi)
end

local function increment_u64_le(buf: buffer, offset: number): ()
	local lo: number = buffer.readu32(buf, offset)
	local hi: number = buffer.readu32(buf, offset + 4)
	if lo == 4294967295 then
		lo = 0
		hi += 1
	else
		lo += 1
	end
	buffer.writeu32(buf, offset, lo)
	buffer.writeu32(buf, offset + 4, hi)
end

local M = {}

function M.on_pre_physics(world: World, cmd: CommandBuffer): ()
	local is_paused: boolean = false
	world:query({ "GameState" }, function(batch)
		if batch.count > 0 then
			local paused_val: number = buffer.readu8(batch.GameState.buffer, batch.GameState.offsets.paused)
			is_paused = paused_val ~= 0
		end
	end)

	if is_paused then
		world:query({ "CharacterController2D", "PlayerState" }, function(batch)
			local cc_buf: buffer = batch.CharacterController2D.buffer
			local cc_stride: number = batch.CharacterController2D.stride
			local dx_off: number = batch.CharacterController2D.offsets.desired_translation_x
			local dy_off: number = batch.CharacterController2D.offsets.desired_translation_y
			local coyote_off: number = batch.CharacterController2D.offsets.coyote_remaining_ticks
			local flags_off: number = batch.CharacterController2D.offsets.flags

			local ps_buf: buffer = batch.PlayerState.buffer
			local ps_stride: number = batch.PlayerState.stride
			local saved_coyote_off: number = batch.PlayerState.offsets.coyote_saved_ticks
			local was_paused_off: number = batch.PlayerState.offsets.was_paused

			for i = 0, batch.count - 1 do
				local cc_base: number = i * cc_stride
				local ps_base: number = i * ps_stride

				local was_paused: number = buffer.readu8(ps_buf, ps_base + was_paused_off)
				local flags: number = buffer.readu32(cc_buf, cc_base + flags_off)
				local grounded: boolean = bit32.band(flags, GROUNDED_FLAG) ~= 0

				if was_paused == 0 then
					local cur_coyote: number = buffer.readu16(cc_buf, cc_base + coyote_off)
					buffer.writeu16(ps_buf, ps_base + saved_coyote_off, cur_coyote)
					buffer.writeu8(ps_buf, ps_base + was_paused_off, 1)
				end

				local saved_coyote: number = buffer.readu16(ps_buf, ps_base + saved_coyote_off)
				buffer.writef32(cc_buf, cc_base + dx_off, 0.0)
				buffer.writef32(cc_buf, cc_base + dy_off, 0.0)

				-- Counteract PhysicsStep airborne saturating_sub(1) so post-step coyote_remaining_ticks
				-- stays bit-frozen across every paused tick.
				if not grounded and saved_coyote > 0 then
					buffer.writeu16(cc_buf, cc_base + coyote_off, saved_coyote + 1)
				else
					buffer.writeu16(cc_buf, cc_base + coyote_off, saved_coyote)
				end
			end
		end)

		-- Keep FlipbookState elapsed = world.tick() - start_tick constant while paused.
		world:query({ "FlipbookState" }, function(batch)
			local fb_buf: buffer = batch.FlipbookState.buffer
			local fb_stride: number = batch.FlipbookState.stride
			local start_off: number = batch.FlipbookState.offsets.start_tick
			for i = 0, batch.count - 1 do
				increment_u64_le(fb_buf, i * fb_stride + start_off)
			end
		end)

		return
	end

	local move_left: boolean = tethys.input.is_pressed("move_left")
	local move_right: boolean = tethys.input.is_pressed("move_right")
	local jump_pressed: boolean = tethys.input.just_pressed("jump")
	local dt: number = tethys.dt()
	local current_tick: number = tethys.tick()

	world:query({ "Transform3D", "CharacterController2D", "PlayerState", "FlipbookState" }, function(batch)
		local tf_buf: buffer = batch.Transform3D.buffer
		local tf_stride: number = batch.Transform3D.stride
		local px_off: number = batch.Transform3D.offsets.pos_x
		local py_off: number = batch.Transform3D.offsets.pos_y
		local pz_off: number = batch.Transform3D.offsets.pos_z

		local cc_buf: buffer = batch.CharacterController2D.buffer
		local cc_stride: number = batch.CharacterController2D.stride
		local dx_off: number = batch.CharacterController2D.offsets.desired_translation_x
		local dy_off: number = batch.CharacterController2D.offsets.desired_translation_y
		local cc_vx_off: number = batch.CharacterController2D.offsets.velocity_x
		local cc_vy_off: number = batch.CharacterController2D.offsets.velocity_y
		local coyote_off: number = batch.CharacterController2D.offsets.coyote_remaining_ticks
		local flags_off: number = batch.CharacterController2D.offsets.flags

		local ps_buf: buffer = batch.PlayerState.buffer
		local ps_stride: number = batch.PlayerState.stride
		local vx_off: number = batch.PlayerState.offsets.vel_x
		local vy_off: number = batch.PlayerState.offsets.vel_y
		local facing_off: number = batch.PlayerState.offsets.facing_right
		local saved_coyote_off: number = batch.PlayerState.offsets.coyote_saved_ticks
		local was_paused_off: number = batch.PlayerState.offsets.was_paused
		local jump_count_off: number = batch.PlayerState.offsets.jump_count

		local fb_buf: buffer = batch.FlipbookState.buffer
		local fb_stride: number = batch.FlipbookState.stride
		local start_off: number = batch.FlipbookState.offsets.start_tick
		local clip_off: number = batch.FlipbookState.offsets.clip_hash

		for i = 0, batch.count - 1 do
			local tf_base: number = i * tf_stride
			local cc_base: number = i * cc_stride
			local ps_base: number = i * ps_stride
			local fb_base: number = i * fb_stride

			local was_paused: number = buffer.readu8(ps_buf, ps_base + was_paused_off)
			local coyote_rem: number = buffer.readu16(cc_buf, cc_base + coyote_off)
			if was_paused ~= 0 then
				coyote_rem = buffer.readu16(ps_buf, ps_base + saved_coyote_off)
				buffer.writeu16(cc_buf, cc_base + coyote_off, coyote_rem)
				buffer.writeu8(ps_buf, ps_base + was_paused_off, 0)
			end

			local flags: number = buffer.readu32(cc_buf, cc_base + flags_off)
			local grounded: boolean = bit32.band(flags, GROUNDED_FLAG) ~= 0

			local dir: number = 0.0
			if move_right then
				dir += 1.0
			end
			if move_left then
				dir -= 1.0
			end

			local vx: number = dir * MOVE_SPEED
			local vy: number = buffer.readf32(ps_buf, ps_base + vy_off)
			local facing_right: number = buffer.readu8(ps_buf, ps_base + facing_off)

			if dir > 0.0 then
				facing_right = 1
			elseif dir < 0.0 then
				facing_right = 0
			end

			if grounded and vy < 0.0 then
				vy = 0.0
			end

			local jumped_now: boolean = false
			if jump_pressed then
				local can_jump: boolean = grounded or (coyote_rem > 0)
				local grounded_num: number = if grounded then 1.0 else 0.0
				tethys.guard("coyote_time", can_jump, {
					coyote_ticks = coyote_rem,
					grounded = grounded_num,
				})
				if can_jump then
					vy = JUMP_SPEED
					coyote_rem = 0
					buffer.writeu16(cc_buf, cc_base + coyote_off, 0)
					local jump_count: number = buffer.readu32(ps_buf, ps_base + jump_count_off)
					buffer.writeu32(ps_buf, ps_base + jump_count_off, jump_count + 1)

					local px: number = buffer.readf32(tf_buf, tf_base + px_off)
					local py: number = buffer.readf32(tf_buf, tf_base + py_off)
					local pz: number = buffer.readf32(tf_buf, tf_base + pz_off)
					cmd:emit_audio(JUMP_SFX, px, py, pz)
					jumped_now = true
				end
			end

			if not jumped_now then
				vy = math.max(MAX_FALL_SPEED, vy + GRAVITY * dt)
			end

			buffer.writef32(cc_buf, cc_base + dx_off, vx * dt)
			buffer.writef32(cc_buf, cc_base + dy_off, vy * dt)
			buffer.writef32(cc_buf, cc_base + cc_vx_off, vx)
			buffer.writef32(cc_buf, cc_base + cc_vy_off, vy)

			buffer.writef32(ps_buf, ps_base + vx_off, vx)
			buffer.writef32(ps_buf, ps_base + vy_off, vy)
			buffer.writeu8(ps_buf, ps_base + facing_off, facing_right)

			local airborne: boolean = (not grounded) or jumped_now
			local target_clip: number = if airborne
				then CLIP_JUMP
				elseif math.abs(vx) > 0.1 then CLIP_RUN
				else CLIP_IDLE

			local cur_clip: number = buffer.readu32(fb_buf, fb_base + clip_off)
			if target_clip ~= cur_clip then
				buffer.writeu32(fb_buf, fb_base + clip_off, target_clip)
				write_u64_le(fb_buf, fb_base + start_off, current_tick)
			end
		end
	end)
end

return M
