#!/usr/bin/env python3
"""Solve the Dabas Sound challenge from a WAV recording.

Run with:
    python -I solve_dabas.py /path/to/dabas-sound.wav

The script separates the recorded notes, estimates their spatial directions,
reconstructs the block grid, and reads the characters in the resulting banner.
"""
import sys
import numpy as np
import scipy.io.wavfile as wavfile
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt

# Audio and reconstruction constants. SLOT is the mixer-grid interval; PRE is
# the amount of audio kept before each note; RM is the radius used by the
# note-position model.
SAMPLE_RATE_HZ, MIXER_SLOT_SAMPLES, TEMPLATE_PREROLL_SAMPLES, POSITION_MODEL_RADIUS = 44100, 441, 441, 48.0

# Per-speaker coefficients for the OpenAL Soft 1.23 7.1 horizontal,
# second-order, dual-band decoder. Each row uses this coefficient order:
# [1, F, Lc, F^2 - Lc^2, 2 * F * Lc].
LOW_FREQUENCY_DECODER_COEFFICIENTS = {'FL': [1/6, 0.28867513, 1/6, 1/6, 0.28867513], 'FR': [1/6, 0.28867513, -1/6, 1/6, -0.28867513],
      'SL': [1/6, 0.0, 1/3, -1/3, 0.0],               'SR': [1/6, 0.0, -1/3, -1/3, 0.0],
      'BL': [1/6, -0.28867513, 1/6, 1/6, -0.28867513], 'BR': [1/6, -0.28867513, -1/6, 1/6, 0.28867513]}
HIGH_FREQUENCY_DECODER_COEFFICIENTS = {'FL': [0.23570226, 0.35355339, 0.20412415, 0.11785113, 0.20412415], 'FR': [0.23570226, 0.35355339, -0.20412415, 0.11785113, -0.20412415],
      'SL': [0.23570226, 0.0, 0.40824829, -0.23570226, 0.0],               'SR': [0.23570226, 0.0, -0.40824829, -0.23570226, 0.0],
      'BL': [0.23570226, -0.35355339, 0.20412415, 0.11785113, -0.20412415], 'BR': [0.23570226, -0.35355339, -0.20412415, 0.11785113, 0.20412415]}
LOW_FREQUENCY_DECODER_COEFFICIENTS = {k: np.array(v) for k, v in LOW_FREQUENCY_DECODER_COEFFICIENTS.items()}
HIGH_FREQUENCY_DECODER_COEFFICIENTS = {k: np.array(v) for k, v in HIGH_FREQUENCY_DECODER_COEFFICIENTS.items()}

# Character patterns used to decode the reconstructed banner. Most glyphs
# occupy a 3-column-wide cell; braces and the underscore use custom patterns.
FONT = {
    '4': ['#.#', '#.#', '.##', '..#', '...'],
    '5': ['###', '##.', '..#', '##.', '...'],
    '6': ['#..', '###', '#.#', '##.', '...'],
    'G': ['###', '#..', '#.#', '###', '...'],
    'N': ['##.', '#.#', '#.#', '#.#', '...'],
    'c': ['...', '###', '#..', '###', '...'],
    'd': ['..#', '###', '#.#', '###', '...'],
    'f': ['##', '#.', '##', '#.'],
    'g': ['...', '###', '###', '..#', '###'],
    'h': ['#..', '###', '#.#', '#.#', '...'],
    'l': ['#', '#', '#', '#', '.'],
    'm': ['...', '###', '#.#', '#.#', '...'],
    's': ['...', '.##', '.#.', '##.', '...'],
    't': ['#.', '##', '#.', '##', '..'],
    'w': ['...', '#.#', '###', '###', '...'],
}
SPECIAL_GLYPHS = {'{': ['..#', '.#.', '.#.', '#..', '.#.', '.#.', '..#'],
            '}': ['#..', '.#.', '.#.', '..#', '.#.', '.#.', '#..'],
            '_': ['...', '...', '...', '...', '...', '###', '...']}


# Calculate the frequency-dependent blend between the low- and high-frequency
# decoder bands.
def low_band_weight(f, f0=400.0):
    w = np.tan(np.pi * np.minimum(f, 0.4999 * SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ) / np.tan(np.pi * f0 / SAMPLE_RATE_HZ)
    return 1.0 / (1.0 + w * w)


# Combine the front, side, and back speaker contributions for the recorded
# stereo channels. The right channel mirrors the left-channel arrangement.
def stereo_channel_coefficients(a, b):
    return (LOW_FREQUENCY_DECODER_COEFFICIENTS['FL'] + a * LOW_FREQUENCY_DECODER_COEFFICIENTS['SL'] + b * LOW_FREQUENCY_DECODER_COEFFICIENTS['BL'], HIGH_FREQUENCY_DECODER_COEFFICIENTS['FL'] + a * HIGH_FREQUENCY_DECODER_COEFFICIENTS['SL'] + b * HIGH_FREQUENCY_DECODER_COEFFICIENTS['BL'],
            LOW_FREQUENCY_DECODER_COEFFICIENTS['FR'] + a * LOW_FREQUENCY_DECODER_COEFFICIENTS['SR'] + b * LOW_FREQUENCY_DECODER_COEFFICIENTS['BR'], HIGH_FREQUENCY_DECODER_COEFFICIENTS['FR'] + a * HIGH_FREQUENCY_DECODER_COEFFICIENTS['SR'] + b * HIGH_FREQUENCY_DECODER_COEFFICIENTS['BR'])


def spatial_basis(F, Lc):
    return np.stack([np.ones_like(F), F, Lc, F * F - Lc * Lc, 2 * F * Lc], -1)


# Build a reusable note template from several note occurrences. The first
# occurrence supplies the initial section; the last occurrence supplies the
# later section after its level is matched to the first.
def build_note_template(audio_residual, s_first, s_second, s_last, LT, skip):
    h_end = s_second - s_first
    H0 = audio_residual[s_first - TEMPLATE_PREROLL_SAMPLES:s_first - TEMPLATE_PREROLL_SAMPLES + h_end]
    T = audio_residual[s_last - TEMPLATE_PREROLL_SAMPLES:s_last - TEMPLATE_PREROLL_SAMPLES + LT]
    M = np.linalg.lstsq(T[skip:h_end], H0[skip:h_end], rcond=None)[0]
    U = np.zeros((LT, 2)); U[:h_end] = H0; U[h_end:len(T)] = T[h_end:] @ M
    return np.linalg.svd(U, full_matrices=False)[0]


# Estimate how each template is divided between the low- and high-frequency
# bands. The result is the least-squares relation between the two channels.
def estimate_band_mapping(U):
    NF = 1 << 17
    Fq = np.fft.rfft(U, NF, axis=0); f = np.fft.rfftfreq(NF, 1 / SAMPLE_RATE_HZ); a = low_band_weight(f)
    m = (f > 20) & (f < 20000)
    cols = np.stack([Fq[m, 1] * a[m], Fq[m, 1] * (1 - a[m]), -Fq[m, 0] * a[m], -Fq[m, 0] * (1 - a[m])], 1)
    return np.linalg.svd(np.r_[cols.real, cols.imag], full_matrices=False)[2][-1]


# Convert fitted stereo template coefficients into four band/channel gains.
def recover_channel_gains(template_fit_coefficients, band_mapping):
    gLF = template_fit_coefficients[:, 0, :] * band_mapping[0] + template_fit_coefficients[:, 1, :] * band_mapping[2]
    gHF = template_fit_coefficients[:, 0, :] * band_mapping[1] + template_fit_coefficients[:, 1, :] * band_mapping[3]
    sg = np.sign(gLF.sum()); gLF *= sg; gHF *= sg
    return np.stack([gLF[:, 0], gHF[:, 0], gLF[:, 1], gHF[:, 1]], 1)


# Run the complete reconstruction pipeline for the supplied WAV file.
def main(wav_path):
    sample_rate, audio_samples = wavfile.read(wav_path); assert sample_rate == SAMPLE_RATE_HZ
    audio_samples = audio_samples.astype(np.float64) / 2 ** 31; audio_sample_count = len(audio_samples)

    # 1. Find note onsets on the mixer grid. A high-pass filtered attack
    # transient makes the start of each note easier to distinguish.
    highpass_filter = butter(6, 7000, btype='high', fs=SAMPLE_RATE_HZ, output='sos'); highpassed_audio = sosfilt(highpass_filter, audio_samples, axis=0)
    mixer_grid_phase = int(np.argmax(np.abs(audio_samples).max(1) > 1e-6)) % MIXER_SLOT_SAMPLES
    n = (audio_sample_count - mixer_grid_phase) // MIXER_SLOT_SAMPLES
    slot_energy = np.sqrt((highpassed_audio[mixer_grid_phase:mixer_grid_phase + n * MIXER_SLOT_SAMPLES].reshape(n, MIXER_SLOT_SAMPLES, 2) ** 2).mean((1, 2)))
    note_onsets = []
    for k in range(1, n):
        if slot_energy[k] > 5 * np.median(slot_energy[max(0, k - 8):k]) and slot_energy[k] > 1e-6:
            s = mixer_grid_phase + k * MIXER_SLOT_SAMPLES
            if not note_onsets or s - note_onsets[-1] > 0.1 * SAMPLE_RATE_HZ: note_onsets.append(s)
    note_onsets = np.array(note_onsets); print('notes found:', len(note_onsets))

    def attack_signature(s):
        return np.linalg.svd(highpassed_audio[s - 100:s + 1200], full_matrices=False)[0][:, 0]
    reference_signature = attack_signature(note_onsets[0])
    pitch_class_ids = np.array([0 if abs(reference_signature @ attack_signature(s)) > 0.9 else 1 for s in note_onsets])
    second_pitch_class_indices = np.flatnonzero(pitch_class_ids == 1)
    print('pitch classes: %d like the first, %d different (indices %s)' % ((pitch_class_ids == 0).sum(), len(second_pitch_class_indices), second_pitch_class_indices))

    # 2. Build one template for each of the two detected pitch classes.
    # Fit and subtract each note in turn ("peeling" it away) so overlapping
    # notes do not obscure the estimates for the remaining notes.
    first_template_length = MIXER_SLOT_SAMPLES * 110; first_note_template = build_note_template(audio_samples, note_onsets[0], note_onsets[1], note_onsets[-1], first_template_length, MIXER_SLOT_SAMPLES * 12)
    audio_residual = audio_samples.copy(); template_fit_coefficients = np.zeros((len(note_onsets), 2, 2)); fit_window_samples = TEMPLATE_PREROLL_SAMPLES + 2205; second_template_length = MIXER_SLOT_SAMPLES * 104
    second_class_start_sample = note_onsets[second_pitch_class_indices[0]] - TEMPLATE_PREROLL_SAMPLES; second_class_end_sample = note_onsets[second_pitch_class_indices[-1]] + second_template_length
    for i, s in enumerate(note_onsets):
        if pitch_class_ids[i] == 1: continue
        fit_start_sample = s - TEMPLATE_PREROLL_SAMPLES; fit_end_sample = fit_start_sample + fit_window_samples
        if fit_start_sample < second_class_end_sample and fit_end_sample > second_class_start_sample: fit_start_sample = second_class_end_sample; fit_end_sample = fit_start_sample + 2205
        template_window = first_note_template[fit_start_sample - (s - TEMPLATE_PREROLL_SAMPLES):fit_end_sample - (s - TEMPLATE_PREROLL_SAMPLES)]
        c = np.linalg.lstsq(template_window, audio_residual[fit_start_sample:fit_end_sample], rcond=None)[0]
        template_fit_coefficients[i] = c; m = min(first_template_length, audio_sample_count - (s - TEMPLATE_PREROLL_SAMPLES)); audio_residual[s - TEMPLATE_PREROLL_SAMPLES:s - TEMPLATE_PREROLL_SAMPLES + m] -= first_note_template[:m] @ c
    second_note_template = build_note_template(audio_residual, note_onsets[second_pitch_class_indices[0]], note_onsets[second_pitch_class_indices[1]], note_onsets[second_pitch_class_indices[-1]], second_template_length, MIXER_SLOT_SAMPLES * 20)
    for i in second_pitch_class_indices:
        s = note_onsets[i]; X = audio_residual[s - TEMPLATE_PREROLL_SAMPLES:s - TEMPLATE_PREROLL_SAMPLES + fit_window_samples]
        c = np.linalg.lstsq(second_note_template[:fit_window_samples], X, rcond=None)[0]
        template_fit_coefficients[i] = c; audio_residual[s - TEMPLATE_PREROLL_SAMPLES:s - TEMPLATE_PREROLL_SAMPLES + second_template_length] -= second_note_template @ c
    print('residual after removing all %d notes: rms %.2e (signal rms %.2e)' % (len(note_onsets), np.sqrt((audio_residual ** 2).mean()), np.sqrt((audio_samples ** 2).mean())))

    # 3. Turn the fitted gains into spatial directions. The first pitch class
    # is used to estimate the stereo down-mix weights shared by both classes.
    first_band_mapping = estimate_band_mapping(first_note_template); second_band_mapping = estimate_band_mapping(second_note_template)
    observed_channel_gains = np.zeros((len(note_onsets), 4))
    observed_channel_gains[pitch_class_ids == 0] = recover_channel_gains(template_fit_coefficients[pitch_class_ids == 0], first_band_mapping); observed_channel_gains[pitch_class_ids == 1] = recover_channel_gains(template_fit_coefficients[pitch_class_ids == 1], second_band_mapping)

    def fit_spatial_directions(idx, downmix_weights=None):
        note_gains = observed_channel_gains[idx]; n = len(note_gains); gain_norms = np.linalg.norm(note_gains, axis=1)[:, None]
        def predict_channel_gains(p):
            a, b = (p[3 * n:] if downmix_weights is None else downmix_weights)
            cs = stereo_channel_coefficients(a, b); B = spatial_basis(p[:n], p[n:2 * n])
            return p[2 * n:3 * n, None] * np.stack([B @ cs[0], B @ cs[1], B @ cs[2], B @ cs[3]], 1)
        candidate_front_directions, candidate_lateral_directions = np.meshgrid(np.linspace(-0.2, 1, 121), np.linspace(-1, 1, 201), indexing='ij')
        candidate_front_directions = candidate_front_directions.ravel(); candidate_lateral_directions = candidate_lateral_directions.ravel(); valid_candidates = candidate_front_directions ** 2 + candidate_lateral_directions ** 2 <= 1; candidate_front_directions = candidate_front_directions[valid_candidates]; candidate_lateral_directions = candidate_lateral_directions[valid_candidates]
        cs = stereo_channel_coefficients(0.126, 0.126); B = spatial_basis(candidate_front_directions, candidate_lateral_directions)
        candidate_gain_vectors = np.stack([B @ cs[0], B @ cs[1], B @ cs[2], B @ cs[3]], 1); initial_parameters = np.zeros(3 * n)
        for i in range(n):
            a = (candidate_gain_vectors @ note_gains[i]) / np.sum(candidate_gain_vectors * candidate_gain_vectors, 1); j = np.argmin(np.sum((a[:, None] * candidate_gain_vectors - note_gains[i]) ** 2, 1))
            initial_parameters[i], initial_parameters[n + i], initial_parameters[2 * n + i] = candidate_front_directions[j], candidate_lateral_directions[j], a[j]
        if downmix_weights is None: initial_parameters = np.r_[initial_parameters, 0.126, 0.126]
        rr = least_squares(lambda p: ((predict_channel_gains(p) - note_gains) / gain_norms).ravel(), initial_parameters, x_scale='jac', xtol=1e-15, ftol=1e-15, gtol=1e-15)
        return rr.x[:n], rr.x[n:2 * n], rr.x[2 * n:3 * n], (rr.x[3 * n:] if downmix_weights is None else downmix_weights)
    first_pitch_class_indices = np.flatnonzero(pitch_class_ids == 0); second_pitch_class_indices = np.flatnonzero(pitch_class_ids == 1)
    first_front_directions, first_lateral_directions, first_note_amplitudes, downmix_weights = fit_spatial_directions(first_pitch_class_indices); second_front_directions, second_lateral_directions, second_note_amplitudes, _ = fit_spatial_directions(second_pitch_class_indices, downmix_weights)
    print('down-mix weights a,b = %.5f %.5f' % (downmix_weights[0], downmix_weights[1]))
    F = np.zeros(len(note_onsets)); Lc = np.zeros(len(note_onsets)); att = np.zeros(len(note_onsets))
    F[first_pitch_class_indices], Lc[first_pitch_class_indices], att[first_pitch_class_indices] = first_front_directions, first_lateral_directions, first_note_amplitudes; F[second_pitch_class_indices], Lc[second_pitch_class_indices], att[second_pitch_class_indices] = second_front_directions, second_lateral_directions, second_note_amplitudes

     # 4. Fit a shared plane and integer block grid to the estimated note
    # positions. The second pitch class has a separate gain scale, calibrated
    # by how closely its reconstructed positions fit the same plane.
    def note_world_positions(q, H, pit, idx):
        rr = POSITION_MODEL_RADIUS * (1 - att[idx] / q); f = rr * F[idx]; l = rr * Lc[idx]
        s = 1 - F[idx] ** 2 - Lc[idx] ** 2; u = -rr * np.sign(s) * np.sqrt(np.abs(s))
        return -l, -f * np.sin(pit) + u * np.cos(pit), f * np.cos(pit) + u * np.sin(pit)
    best_plane_fit = None
    for q in np.arange(1.0, 1.6, 0.005):
        rr = POSITION_MODEL_RADIUS * (1 - att[first_pitch_class_indices] / q); f = rr * first_front_directions; s = 1 - first_front_directions ** 2 - first_lateral_directions ** 2
        u = -rr * np.sign(s) * np.sqrt(np.abs(s)); template_window = np.stack([f, np.ones(len(f))], 1)
        c = np.linalg.lstsq(template_window, u, rcond=None)[0]; fit_error = np.sqrt(np.mean((u - template_window @ c) ** 2))
        if best_plane_fit is None or fit_error < best_plane_fit[0]: best_plane_fit = (fit_error, q, np.arctan(c[0]), -c[1] * np.cos(np.arctan(c[0])))
    _, q, pit, H = best_plane_fit
    X, Y, Z = note_world_positions(q, H, pit, first_pitch_class_indices)
    grid_origin_x = np.angle(np.mean(np.exp(2j * np.pi * X))) / (2 * np.pi)
    grid_origin_z = np.angle(np.mean(np.exp(2j * np.pi * Z))) / (2 * np.pi)
    def plane_and_grid_residual(p):
        X, Y, Z = note_world_positions(p[0], p[1], p[2], first_pitch_class_indices); x_offset = X - p[3]; z_offset = Z - p[4]
        return np.r_[Y + p[1], x_offset - np.round(x_offset), z_offset - np.round(z_offset)]
    rr = least_squares(plane_and_grid_residual, [q, H, pit, grid_origin_x, grid_origin_z], x_scale=[1e-3, 1e-2, 1e-3, 1e-2, 1e-2])
    q, H, pit, grid_origin_x, grid_origin_z = rr.x
    residual_components = rr.fun.reshape(3, -1)
    print('listener: %.3f blocks up, pitch %.2f deg; lattice residual rms %.4f' % (H, np.degrees(pit), np.sqrt((residual_components ** 2).mean())))
    second_class_scale_fit = None   # the other pitch class has its own template gain: calibrate by planarity
    for second_class_gain_scale in np.arange(0.5, 3, 0.0005):
        second_class_world_y = note_world_positions(second_class_gain_scale, H, pit, second_pitch_class_indices)[1]; fit_error = np.sqrt(np.mean((second_class_world_y + H) ** 2))
        if second_class_scale_fit is None or fit_error < second_class_scale_fit[0]: second_class_scale_fit = (fit_error, second_class_gain_scale)
    grid_columns = np.zeros(len(note_onsets), int); grid_rows = np.zeros(len(note_onsets), int)
    X, Y, Z = note_world_positions(q, H, pit, first_pitch_class_indices); grid_columns[first_pitch_class_indices] = np.round(X - grid_origin_x); grid_rows[first_pitch_class_indices] = np.round(Z - grid_origin_z)
    second_class_world_x, second_class_world_y, second_class_world_z = note_world_positions(second_class_scale_fit[1], H, pit, second_pitch_class_indices); grid_columns[second_pitch_class_indices] = np.round(second_class_world_x - grid_origin_x); grid_rows[second_pitch_class_indices] = np.round(second_class_world_z - grid_origin_z)

    # 5. Place the recovered note positions on a character grid and print it.
    minimum_column, maximum_column, minimum_row, maximum_row = grid_columns.min(), grid_columns.max(), grid_rows.min(), grid_rows.max()
    character_grid = [[' '] * (maximum_column - minimum_column + 1) for _ in range(maximum_row - minimum_row + 1)]
    for x, y in zip(grid_columns, grid_rows): character_grid[maximum_row - y][x - minimum_column] = '#'
    for line in character_grid: print('   ' + ''.join(line))
    character_cell_count = (maximum_column - minimum_column + 1) // 3

    # 6. Split the grid into fixed-width character cells and compare each
    # cell with the built-in glyph patterns.
    def get_character_cell_pixels(k):
        m = (grid_columns >= minimum_column + 3 * k) & (grid_columns < minimum_column + 3 * k + 3)
        return frozenset((int(x - minimum_column - 3 * k), int(y)) for x, y in zip(grid_columns[m], grid_rows[m]))
    def build_glyph_lookup(glyph_baseline_row):
        glyph_lookup = {}
        for character, glyph_rows in FONT.items():
            w = len(glyph_rows[0])
            for off in range(0, 3 - w + 1):
                st = frozenset((off + x, glyph_baseline_row + 4 - j) for j, rr_ in enumerate(glyph_rows) for x, c in enumerate(rr_) if c == '#')
                glyph_lookup.setdefault(st, []).append(character)
        for character, glyph_rows in SPECIAL_GLYPHS.items():
            st = frozenset((x, glyph_baseline_row + 5 - j) for j, rr_ in enumerate(glyph_rows) for x, c in enumerate(rr_) if c == '#')
            glyph_lookup.setdefault(st, []).append(character)
        return glyph_lookup
    best_glyph_alignment = None
    for glyph_baseline_row in range(minimum_row, maximum_row + 1):
        glyph_lookup = build_glyph_lookup(glyph_baseline_row); exact_glyph_matches = sum(get_character_cell_pixels(k) in glyph_lookup for k in range(character_cell_count))
        if best_glyph_alignment is None or exact_glyph_matches > best_glyph_alignment[0]: best_glyph_alignment = (exact_glyph_matches, glyph_baseline_row, glyph_lookup)
    exact_glyph_matches, glyph_baseline_row, glyph_lookup = best_glyph_alignment
    print('glyph matching: %d of %d cells match a font glyph exactly' % (exact_glyph_matches, character_cell_count))
    decoded_flag = ''.join((glyph_lookup.get(get_character_cell_pixels(k), ['?'])[0]) for k in range(character_cell_count))
    print('FLAG:', decoded_flag)


if __name__ == '__main__':
    main(sys.argv[1])

