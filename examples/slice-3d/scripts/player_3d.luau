--!strict

local MOVE_SPEED: number = 5.5
local GRAVITY: number = -24.0
local MAX_FALL_SPEED: number = -20.0
local GROUNDED_FLAG: number = 1
local ATTACK_DURATION_TICKS: number = 24
local STEP_INTERVAL_TICKS: number = 18

local STEP_SFX: number = tethys.audio.cue_id("assets/audio/step.wav")
local ATTACK_SFX: number = tethys.audio.cue_id("assets/audio/attack.wav")
local CLIP_IDLE: number = tethys.anim.clip_id("idle")
local CLIP_RUN: number = tethys.anim.clip_id("run")
local CLIP_ATTACK: number = tethys.anim.clip_id("attack")
local LOOP_FLAG: number = tethys.anim.FLAG_LOOP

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
		world:query({ "CharacterController3D" }, function(batch)
			local cc_buf: buffer = batch.CharacterController3D.buffer
			local cc_stride: number = batch.CharacterController3D.stride
			local dx_off: number = batch.CharacterController3D.offsets.desired_translation_x
			local dy_off: number = batch.CharacterController3D.offsets.desired_translation_y
			local dz_off: number = batch.CharacterController3D.offsets.desired_translation_z

			for i = 0, batch.count - 1 do
				local cc_base: number = i * cc_stride
				buffer.writef32(cc_buf, cc_base + dx_off, 0.0)
				buffer.writef32(cc_buf, cc_base + dy_off, 0.0)
				buffer.writef32(cc_buf, cc_base + dz_off, 0.0)
			end
		end)

		-- Keep SkeletalAnimState elapsed = current_tick - start_tick bit-frozen while paused.
		world:query({ "SkeletalAnimState" }, function(batch)
			local anim_buf: buffer = batch.SkeletalAnimState.buffer
			local anim_stride: number = batch.SkeletalAnimState.stride
			local start_off: number = batch.SkeletalAnimState.offsets.start_tick
			for i = 0, batch.count - 1 do
				increment_u64_le(anim_buf, i * anim_stride + start_off)
			end
		end)

		return
	end

	local move_left: boolean = tethys.input.is_pressed("move_left")
	local move_right: boolean = tethys.input.is_pressed("move_right")
	local move_forward: boolean = tethys.input.is_pressed("move_forward")
	local move_back: boolean = tethys.input.is_pressed("move_back")
	local attack_pressed: boolean = tethys.input.just_pressed("attack") or tethys.input.just_pressed("interact")
	local dt: number = tethys.dt()
	local current_tick: number = tethys.tick()

	world:query({ "Transform3D", "CharacterController3D", "PlayerState", "SkeletalAnimState" }, function(batch)
		local tf_buf: buffer = batch.Transform3D.buffer
		local tf_stride: number = batch.Transform3D.stride
		local px_off: number = batch.Transform3D.offsets.pos_x
		local py_off: number = batch.Transform3D.offsets.pos_y
		local pz_off: number = batch.Transform3D.offsets.pos_z
		local rx_off: number = batch.Transform3D.offsets.rot_x
		local ry_off: number = batch.Transform3D.offsets.rot_y
		local rz_off: number = batch.Transform3D.offsets.rot_z
		local rw_off: number = batch.Transform3D.offsets.rot_w

		local cc_buf: buffer = batch.CharacterController3D.buffer
		local cc_stride: number = batch.CharacterController3D.stride
		local dx_off: number = batch.CharacterController3D.offsets.desired_translation_x
		local dy_off: number = batch.CharacterController3D.offsets.desired_translation_y
		local dz_off: number = batch.CharacterController3D.offsets.desired_translation_z
		local cc_vx_off: number = batch.CharacterController3D.offsets.velocity_x
		local cc_vy_off: number = batch.CharacterController3D.offsets.velocity_y
		local cc_vz_off: number = batch.CharacterController3D.offsets.velocity_z
		local cc_flags_off: number = batch.CharacterController3D.offsets.flags

		local ps_buf: buffer = batch.PlayerState.buffer
		local ps_stride: number = batch.PlayerState.stride
		local vx_off: number = batch.PlayerState.offsets.vel_x
		local vy_off: number = batch.PlayerState.offsets.vel_y
		local vz_off: number = batch.PlayerState.offsets.vel_z
		local yaw_off: number = batch.PlayerState.offsets.facing_yaw
		local atk_rem_off: number = batch.PlayerState.offsets.attack_ticks_remaining
		local step_cd_off: number = batch.PlayerState.offsets.step_cooldown_ticks
		local atk_cnt_off: number = batch.PlayerState.offsets.attack_count

		local sk_buf: buffer = batch.SkeletalAnimState.buffer
		local sk_stride: number = batch.SkeletalAnimState.stride
		local start_off: number = batch.SkeletalAnimState.offsets.start_tick
		local clip_off: number = batch.SkeletalAnimState.offsets.clip_hash
		local sk_flags_off: number = batch.SkeletalAnimState.offsets.flags

		for i = 0, batch.count - 1 do
			local tf_base: number = i * tf_stride
			local cc_base: number = i * cc_stride
			local ps_base: number = i * ps_stride
			local sk_base: number = i * sk_stride

			local cc_flags: number = buffer.readu32(cc_buf, cc_base + cc_flags_off)
			local grounded: boolean = bit32.band(cc_flags, GROUNDED_FLAG) ~= 0

			local mx: number = 0.0
			local mz: number = 0.0
			if move_right then
				mx += 1.0
			end
			if move_left then
				mx -= 1.0
			end
			if move_forward then
				mz -= 1.0
			end
			if move_back then
				mz += 1.0
			end

			local move_len: number = math.sqrt(mx * mx + mz * mz)
			local moving: boolean = move_len > 0.001
			if moving then
				mx = mx / move_len
				mz = mz / move_len
			end

			local vx: number = mx * MOVE_SPEED
			local vz: number = mz * MOVE_SPEED
			local vy: number = buffer.readf32(ps_buf, ps_base + vy_off)
			if grounded and vy < 0.0 then
				vy = 0.0
			end
			vy = math.max(MAX_FALL_SPEED, vy + GRAVITY * dt)

			local yaw: number = buffer.readf32(ps_buf, ps_base + yaw_off)
			if moving then
				yaw = math.atan2(-mx, -mz)
				buffer.writef32(ps_buf, ps_base + yaw_off, yaw)
			end
			local half_yaw: number = yaw * 0.5
			buffer.writef32(tf_buf, tf_base + rx_off, 0.0)
			buffer.writef32(tf_buf, tf_base + ry_off, math.sin(half_yaw))
			buffer.writef32(tf_buf, tf_base + rz_off, 0.0)
			buffer.writef32(tf_buf, tf_base + rw_off, math.cos(half_yaw))

			buffer.writef32(cc_buf, cc_base + dx_off, vx * dt)
			buffer.writef32(cc_buf, cc_base + dy_off, vy * dt)
			buffer.writef32(cc_buf, cc_base + dz_off, vz * dt)
			buffer.writef32(cc_buf, cc_base + cc_vx_off, vx)
			buffer.writef32(cc_buf, cc_base + cc_vy_off, vy)
			buffer.writef32(cc_buf, cc_base + cc_vz_off, vz)

			buffer.writef32(ps_buf, ps_base + vx_off, vx)
			buffer.writef32(ps_buf, ps_base + vy_off, vy)
			buffer.writef32(ps_buf, ps_base + vz_off, vz)

			local px: number = buffer.readf32(tf_buf, tf_base + px_off)
			local py: number = buffer.readf32(tf_buf, tf_base + py_off)
			local pz: number = buffer.readf32(tf_buf, tf_base + pz_off)

			local atk_rem: number = buffer.readu16(ps_buf, ps_base + atk_rem_off)
			local started_attack: boolean = false
			if attack_pressed and atk_rem == 0 then
				atk_rem = ATTACK_DURATION_TICKS
				started_attack = true
				local atk_cnt: number = buffer.readu32(ps_buf, ps_base + atk_cnt_off) + 1
				buffer.writeu32(ps_buf, ps_base + atk_cnt_off, atk_cnt)
				buffer.writeu16(ps_buf, ps_base + atk_rem_off, atk_rem)

				buffer.writeu32(sk_buf, sk_base + clip_off, CLIP_ATTACK)
				write_u64_le(sk_buf, sk_base + start_off, current_tick)
				buffer.writeu32(sk_buf, sk_base + sk_flags_off, 0)

				cmd:emit_audio(ATTACK_SFX, px, py, pz)
				tethys.guard("attack_range", true, {
					attack_count = atk_cnt,
				})
			elseif atk_rem > 0 then
				atk_rem -= 1
				buffer.writeu16(ps_buf, ps_base + atk_rem_off, atk_rem)
			end

			if atk_rem == 0 and not started_attack then
				local target_clip: number = if moving then CLIP_RUN else CLIP_IDLE
				local cur_clip: number = buffer.readu32(sk_buf, sk_base + clip_off)
				local cur_flags: number = buffer.readu32(sk_buf, sk_base + sk_flags_off)
				if cur_clip ~= target_clip or cur_flags ~= LOOP_FLAG then
					buffer.writeu32(sk_buf, sk_base + clip_off, target_clip)
					write_u64_le(sk_buf, sk_base + start_off, current_tick)
					buffer.writeu32(sk_buf, sk_base + sk_flags_off, LOOP_FLAG)
				end
			end

			local step_cd: number = buffer.readu16(ps_buf, ps_base + step_cd_off)
			if step_cd > 0 then
				step_cd -= 1
			end
			if moving and grounded and step_cd == 0 then
				cmd:emit_audio(STEP_SFX, px, py, pz)
				step_cd = STEP_INTERVAL_TICKS
			end
			buffer.writeu16(ps_buf, ps_base + step_cd_off, step_cd)
		end
	end)
end

return M
