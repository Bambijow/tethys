--!strict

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
		return
	end

	local toggle_cam: boolean = tethys.input.just_pressed("camera_toggle")

	local has_hero: boolean = false
	local hx: number = 0.0
	local hy: number = 0.0
	local hz: number = 0.0

	world:query({ "Transform3D", "PlayerState" }, function(batch)
		if batch.count > 0 then
			local tf_buf: buffer = batch.Transform3D.buffer
			hx = buffer.readf32(tf_buf, batch.Transform3D.offsets.pos_x)
			hy = buffer.readf32(tf_buf, batch.Transform3D.offsets.pos_y)
			hz = buffer.readf32(tf_buf, batch.Transform3D.offsets.pos_z)
			has_hero = true
		end
	end)

	if not has_hero then
		return
	end

	world:query({ "Transform3D", "Camera3D", "CameraRigState" }, function(batch)
		local tf_buf: buffer = batch.Transform3D.buffer
		local tf_stride: number = batch.Transform3D.stride
		local px_off: number = batch.Transform3D.offsets.pos_x
		local py_off: number = batch.Transform3D.offsets.pos_y
		local pz_off: number = batch.Transform3D.offsets.pos_z

		local cam_buf: buffer = batch.Camera3D.buffer
		local cam_stride: number = batch.Camera3D.stride
		local tx_off: number = batch.Camera3D.offsets.target_x
		local ty_off: number = batch.Camera3D.offsets.target_y
		local tz_off: number = batch.Camera3D.offsets.target_z
		local ux_off: number = batch.Camera3D.offsets.up_x
		local uy_off: number = batch.Camera3D.offsets.up_y
		local uz_off: number = batch.Camera3D.offsets.up_z

		local rig_buf: buffer = batch.CameraRigState.buffer
		local rig_stride: number = batch.CameraRigState.stride
		local mode_off: number = batch.CameraRigState.offsets.mode
		local synced_off: number = batch.CameraRigState.offsets.hud_synced
		local last_mode_off: number = batch.CameraRigState.offsets.last_mode

		for i = 0, batch.count - 1 do
			local tf_base: number = i * tf_stride
			local cam_base: number = i * cam_stride
			local rig_base: number = i * rig_stride

			local mode: number = buffer.readu8(rig_buf, rig_base + mode_off)
			if toggle_cam then
				mode = if mode == 0 then 1 else 0
				buffer.writeu8(rig_buf, rig_base + mode_off, mode)
			end

			local synced: number = buffer.readu8(rig_buf, rig_base + synced_off)
			local last_mode: number = buffer.readu8(rig_buf, rig_base + last_mode_off)
			if synced == 0 or mode ~= last_mode then
				cmd:set_ui_text("hud_camera_text", if mode == 0 then "Camera: TPS" else "Camera: Top-Down")
				buffer.writeu8(rig_buf, rig_base + synced_off, 1)
				buffer.writeu8(rig_buf, rig_base + last_mode_off, mode)
			end

			if mode == 0 then
				-- TPS mode: behind and above hero
				buffer.writef32(tf_buf, tf_base + px_off, hx)
				buffer.writef32(tf_buf, tf_base + py_off, hy + 4.5)
				buffer.writef32(tf_buf, tf_base + pz_off, hz + 6.5)

				buffer.writef32(cam_buf, cam_base + tx_off, hx)
				buffer.writef32(cam_buf, cam_base + ty_off, hy + 1.0)
				buffer.writef32(cam_buf, cam_base + tz_off, hz)

				buffer.writef32(cam_buf, cam_base + ux_off, 0.0)
				buffer.writef32(cam_buf, cam_base + uy_off, 1.0)
				buffer.writef32(cam_buf, cam_base + uz_off, 0.0)
			else
				-- Top-Down mode: overhead looking down with explicit non-collinear up vector [0, 0, -1]
				buffer.writef32(tf_buf, tf_base + px_off, hx)
				buffer.writef32(tf_buf, tf_base + py_off, hy + 12.0)
				buffer.writef32(tf_buf, tf_base + pz_off, hz + 0.001)

				buffer.writef32(cam_buf, cam_base + tx_off, hx)
				buffer.writef32(cam_buf, cam_base + ty_off, hy + 0.5)
				buffer.writef32(cam_buf, cam_base + tz_off, hz)

				buffer.writef32(cam_buf, cam_base + ux_off, 0.0)
				buffer.writef32(cam_buf, cam_base + uy_off, 0.0)
				buffer.writef32(cam_buf, cam_base + uz_off, -1.0)
			end
		end
	end)
end

return M
