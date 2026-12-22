#define _USE_MATH_DEFINES
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <SDK/foobar2000.h>

#include <commctrl.h>
#include <atlbase.h>
#include <atlwin.h>
#include <atlapp.h>
extern CAppModule _Module;
#include <atlctrls.h>
#include <atlcrack.h>
#include <atlmisc.h>

#include <helpers/atl-misc.h>
#include <helpers/DarkMode.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>
#include <map>
#include <complex>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct PixelBGRA {
	BYTE b, g, r, a;
};

static const GUID guid_cfg_thickness = { 0x1a2b3c4d, 0x1111, 0x4a22, { 0x81, 0x10, 0x01, 0x02, 0x03, 0x04, 0x05, 0x01 } };
static const GUID guid_cfg_fps = { 0x1a2b3c4d, 0x2222, 0x4a22, { 0x81, 0x10, 0x01, 0x02, 0x03, 0x04, 0x05, 0x02 } };
static const GUID guid_cfg_decay = { 0x1a2b3c4d, 0x3333, 0x4a22, { 0x81, 0x10, 0x01, 0x02, 0x03, 0x04, 0x05, 0x03 } };
static const GUID guid_cfg_color_scheme = { 0x1a2b3c4d, 0x4444, 0x4a22, { 0x81, 0x10, 0x01, 0x02, 0x03, 0x04, 0x05, 0x04 } };
static const GUID guid_ultravis_prefpage = { 0x1a2b3c4d, 0x5555, 0x4a22, { 0x81, 0x10, 0x01, 0x02, 0x03, 0x04, 0x05, 0x05 } };

enum ColorScheme : t_int32 {
	SCHEME_RAINBOW = 0,
	SCHEME_CYAN_MAGENTA = 1,
	SCHEME_FIRE = 2,
	SCHEME_MATRIX_GREEN = 3
};

static cfg_int cfg_line_thickness_x10(guid_cfg_thickness, 20);  // 2.0 px
static cfg_int cfg_target_fps(guid_cfg_fps, 60);                // 60 fps
static cfg_int cfg_decay_percent(guid_cfg_decay, 100);          // 100% originally designed decay rate
static cfg_int cfg_color_scheme(guid_cfg_color_scheme, SCHEME_RAINBOW);

class IUltraVisConfigListener {
public:
	virtual void OnConfigChanged() = 0;
protected:
	~IUltraVisConfigListener() = default;
};

static std::vector<IUltraVisConfigListener*> g_config_listeners;

static void RegisterConfigListener(IUltraVisConfigListener* l) {
	g_config_listeners.push_back(l);
}
static void UnregisterConfigListener(IUltraVisConfigListener* l) {
	g_config_listeners.erase(std::remove(g_config_listeners.begin(), g_config_listeners.end(), l), g_config_listeners.end());
}
static void NotifyConfigListeners() {
	for (auto* l : g_config_listeners) l->OnConfigChanged();
}

inline void GetSpectrumColor(float progress, int scheme, BYTE& r, BYTE& g, BYTE& b) {
	progress = std::clamp(progress, 0.0f, 1.0f);
	switch (scheme) {
	case SCHEME_CYAN_MAGENTA:
		r = static_cast<BYTE>(progress * 255.0f);
		g = static_cast<BYTE>((1.0f - progress * 0.65f) * 230.0f);
		b = 255;
		break;
	case SCHEME_FIRE:
		r = static_cast<BYTE>(std::clamp(progress * 2.2f, 0.25f, 1.0f) * 255.0f);
		g = static_cast<BYTE>(std::clamp((progress - 0.25f) * 1.6f, 0.0f, 1.0f) * 235.0f);
		b = static_cast<BYTE>(std::clamp((progress - 0.72f) * 3.5f, 0.0f, 1.0f) * 255.0f);
		break;
	case SCHEME_MATRIX_GREEN:
		r = static_cast<BYTE>(progress * progress * 140.0f);
		g = static_cast<BYTE>((0.35f + 0.65f * progress) * 255.0f);
		b = static_cast<BYTE>(progress * 110.0f);
		break;
	case SCHEME_RAINBOW:
	default: {
		float angle = (1.0f - progress) * 5.0f + ((float)M_PI * 2.0f - 5.0f);
		r = static_cast<BYTE>(std::clamp((std::cos(angle) * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
		g = static_cast<BYTE>(std::clamp((std::cos(angle + 2.0f * (float)M_PI / 3.0f) * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
		b = static_cast<BYTE>(std::clamp((std::cos(angle + 4.0f * (float)M_PI / 3.0f) * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
		break;
	}
	}
}

inline void InterpolateSpline(const std::vector<float>& x_pts, const std::vector<float>& y_pts, int num_output,
	std::vector<float>& out_x, std::vector<float>& out_y) {
	out_x.clear();
	out_y.clear();
	int n = (int)x_pts.size();
	if (n < 2 || num_output < 2) return;

	out_x.reserve(num_output);
	out_y.reserve(num_output);

	for (int i = 0; i < num_output; ++i) {
		float t_global = (float)i / (num_output - 1) * (n - 1);
		int idx = (int)std::floor(t_global);
		if (idx >= n - 1) idx = n - 2;
		float t = t_global - idx;

		int p0 = (std::max)(0, idx - 1);
		int p1 = idx;
		int p2 = idx + 1;
		int p3 = (std::min)(n - 1, idx + 2);

		auto catmull_rom = [](float v0, float v1, float v2, float v3, float t) {
			return 0.5f * ((2.0f * v1) + (-v0 + v2) * t + (2.0f * v0 - 5.0f * v1 + 4.0f * v2 - v3) * t * t +
				(-v0 + 3.0f * v1 - 3.0f * v2 + v3) * t * t * t);
			};

		out_x.push_back(catmull_rom(x_pts[p0], x_pts[p1], x_pts[p2], x_pts[p3], t));
		out_y.push_back(catmull_rom(y_pts[p0], y_pts[p1], y_pts[p2], y_pts[p3], t));
	}
}

class SpectrumPlan {
	typedef std::complex<double> cplx;
	int N, L;
	std::vector<float> hann;
	std::vector<cplx> chirp;      // exp(-i*pi*n^2/N)
	std::vector<cplx> kernel_fft; // FFT of conjugated chirp, length L
	std::vector<cplx> roots;      // exp(-2*pi*i*j/L), j < L/2
	std::vector<cplx> work;

	void Fft(std::vector<cplx>& a, bool inverse) const {
		for (int i = 1, j = 0; i < L; ++i) {
			int bit = L >> 1;
			for (; j & bit; bit >>= 1) j ^= bit;
			j ^= bit;
			if (i < j) std::swap(a[i], a[j]);
		}
		for (int len = 2; len <= L; len <<= 1) {
			int half = len >> 1;
			int stride = L / len;
			for (int i = 0; i < L; i += len) {
				for (int k = 0; k < half; ++k) {
					cplx w = inverse ? std::conj(roots[k * stride]) : roots[k * stride];
					cplx u = a[i + k];
					cplx v = a[i + k + half] * w;
					a[i + k] = u + v;
					a[i + k + half] = u - v;
				}
			}
		}
	}

public:
	explicit SpectrumPlan(int num_samples) : N(num_samples), L(1) {
		while (L < 2 * N - 1) L <<= 1;

		hann.resize(N);
		for (int i = 0; i < N; ++i)
			hann[i] = 0.5f * (1.0f - std::cos(2.0f * (float)M_PI * i / (N - 1)));

		chirp.resize(N);
		for (int n = 0; n < N; ++n) {
			long long sq = ((long long)n * n) % (2LL * N);
			chirp[n] = std::polar(1.0, -M_PI * (double)sq / N);
		}

		roots.resize(L / 2);
		for (int j = 0; j < L / 2; ++j)
			roots[j] = std::polar(1.0, -2.0 * M_PI * j / L);

		kernel_fft.assign(L, cplx(0.0, 0.0));
		kernel_fft[0] = std::conj(chirp[0]);
		for (int n = 1; n < N; ++n)
			kernel_fft[n] = kernel_fft[L - n] = std::conj(chirp[n]);
		Fft(kernel_fft, false);
		work.resize(L);
	}

	void Compute(const float* left, const float* right, std::vector<float>& mag_l, std::vector<float>& mag_r) {
		int M = N / 2;
		for (int n = 0; n < N; ++n)
			work[n] = cplx(left[n] * hann[n], right[n] * hann[n]) * chirp[n];
		std::fill(work.begin() + N, work.end(), cplx(0.0, 0.0));
		Fft(work, false);
		for (int i = 0; i < L; ++i) work[i] *= kernel_fft[i];
		Fft(work, true);
		double scale = 1.0 / L;
		for (int k = 0; k < N; ++k) work[k] *= chirp[k] * scale;

		mag_l.resize(M);
		mag_r.resize(M);
		for (int k = 0; k < M; ++k) {
			cplx zk = work[k];
			cplx zc = std::conj(work[(N - k) % N]);
			mag_l[k] = (float)(std::abs(zk + zc) * 0.5 / N);
			mag_r[k] = (float)(std::abs(zk - zc) * 0.5 / N);
		}
	}
};

class RowPool {
	int count;
	std::vector<std::thread> workers;
	std::mutex mutex;
	std::condition_variable start, done;
	const std::function<void(int, int)>* job = nullptr;
	int job_rows = 0, job_parts = 0, pending = 0;
	unsigned generation = 0;
	bool stop = false;

	void Worker(int id) {
		unsigned seen = 0;
		for (;;) {
			const std::function<void(int, int)>* fn;
			int rows, parts;
			{
				std::unique_lock<std::mutex> lock(mutex);
				start.wait(lock, [&] { return stop || generation != seen; });
				if (stop) return;
				seen = generation;
				fn = job;
				rows = job_rows;
				parts = job_parts;
			}
			if (id >= parts) continue;
			(*fn)(rows * id / parts, rows * (id + 1) / parts);
			std::lock_guard<std::mutex> lock(mutex);
			if (--pending == 0) done.notify_one();
		}
	}

public:
	explicit RowPool(int threads = 0)
		: count(threads > 0 ? threads : std::clamp((int)std::thread::hardware_concurrency(), 1, 8)) {
		for (int i = 1; i < count; ++i)
			workers.emplace_back([this, i] { Worker(i); });
	}

	~RowPool() {
		{
			std::lock_guard<std::mutex> lock(mutex);
			stop = true;
		}
		start.notify_all();
		for (auto& t : workers) t.join();
	}

	void Run(int rows, const std::function<void(int, int)>& fn) {
		int parts = (std::min)(count, rows);
		if (parts <= 1) {
			fn(0, rows);
			return;
		}
		{
			std::lock_guard<std::mutex> lock(mutex);
			job = &fn;
			job_rows = rows;
			job_parts = parts;
			pending = parts - 1;
			++generation;
		}
		start.notify_all();
		fn(0, rows / parts);
		std::unique_lock<std::mutex> lock(mutex);
		done.wait(lock, [&] { return pending == 0; });
	}
};

class UltraVisRenderer {
	int width = 0, height = 0;
	float line_thickness = 2.0f;
	float decay_scale = 1.0f;
	int color_scheme = SCHEME_RAINBOW;

	std::vector<PixelBGRA> internal_buffer;
	std::vector<PixelBGRA> next_buffer;
	std::map<int, SpectrumPlan> plans;
	RowPool pool;

	std::vector<float> left_chan, right_chan, fft_left, fft_right;
	std::vector<float> x_left_pts, y_left_pts, x_right_pts, y_right_pts;
	std::vector<float> s_x_l, s_y_l, s_x_r, s_y_r;
	std::vector<float> phase_x_pts, phase_y_pts, s_p_x, s_p_y;

public:
	void ApplySettings(float thickness, int decay_pct, int scheme) {
		line_thickness = std::clamp(thickness, 0.2f, 20.0f);
		decay_scale = std::clamp(decay_pct, 50, 120) / 100.0f;
		color_scheme = scheme;
	}

	void Resize(int w, int h) {
		if (w <= 0 || h <= 0 || (w == width && h == height)) return;
		width = w;
		height = h;
		size_t count = static_cast<size_t>(width) * height;
		internal_buffer.assign(count, PixelBGRA{ 0, 0, 0, 0 });
		next_buffer.resize(count);
	}

	const PixelBGRA* GetBuffer() const { return internal_buffer.data(); }
	int GetWidth() const { return width; }
	int GetHeight() const { return height; }
	RowPool& GetPool() { return pool; }

	void DrawLineAA(float x0, float y0, float x1, float y1, BYTE r0, BYTE g0, BYTE b0, BYTE r1, BYTE g1, BYTE b1, BYTE a) {
		if (line_thickness <= 0.0f || width <= 0 || height <= 0) return;

		auto plot_rgb = [&](int x, int y, float alpha_factor, BYTE r, BYTE g, BYTE b) {
			if (x >= 0 && x < width && y >= 0 && y < height && alpha_factor > 0.0f)
			{
				PixelBGRA& dest = internal_buffer[static_cast<size_t>(y) * width + x];
				BYTE target_a = static_cast<BYTE>(std::clamp(a * alpha_factor, 0.0f, 255.0f));

				dest.r = (std::max)(dest.r, r);
				dest.g = (std::max)(dest.g, g);
				dest.b = (std::max)(dest.b, b);
				dest.a = (std::max)(dest.a, target_a);
			}
		};

		auto plot = [&](int x, int y, float alpha_factor, float t) {
			BYTE r = static_cast<BYTE>(std::clamp(r0 + (r1 - r0) * t + 0.5f, 0.0f, 255.0f));
			BYTE g = static_cast<BYTE>(std::clamp(g0 + (g1 - g0) * t + 0.5f, 0.0f, 255.0f));
			BYTE b = static_cast<BYTE>(std::clamp(b0 + (b1 - b0) * t + 0.5f, 0.0f, 255.0f));
			plot_rgb(x, y, alpha_factor, r, g, b);
		};

		auto ipart = [](float x) -> int { return static_cast<int>(std::floor(x)); };
		auto fpart = [](float x) -> float { return x - std::floor(x); };
		auto rfpart = [&](float x) -> float { return 1.0f - fpart(x); };

		auto draw_cap = [&](float cx, float cy, BYTE r, BYTE g, BYTE b) {
			float rad = 0.5f * line_thickness;
			if (rad <= 0.65f) return;
			int min_x = ipart(cx - rad - 1.0f), max_x = ipart(cx + rad + 1.0f);
			int min_y = ipart(cy - rad - 1.0f), max_y = ipart(cy + rad + 1.0f);
			for (int py = min_y; py <= max_y; ++py) {
				for (int px = min_x; px <= max_x; ++px) {
					float d = std::hypot(px - cx, py - cy);
					float cov = std::clamp(rad + 0.5f - d, 0.0f, 1.0f);
					if (cov > 0.0f) {
						plot_rgb(px, py, cov * 0.5f, r, g, b);
					}
				}
			}
			};
		draw_cap(x0, y0, r0, g0, b0);
		draw_cap(x1, y1, r1, g1, b1);

		bool steep = std::abs(y1 - y0) > std::abs(x1 - x0);
		if (steep) { std::swap(x0, y0); std::swap(x1, y1); }
		if (x0 > x1) {
			std::swap(x0, x1); std::swap(y0, y1);
			std::swap(r0, r1); std::swap(g0, g1); std::swap(b0, b1);
		}

		float dx = x1 - x0, dy = y1 - y0;
		float gradient = (dx == 0.0f) ? 1.0f : dy / dx;
		float cos_theta = 1.0f / std::sqrt(1.0f + gradient * gradient);
		float half_w = 0.5f * (line_thickness / cos_theta);

		auto draw_slice = [&](int x, float y_center, float x_weight, float t) {
			if (x_weight <= 0.0f) return;
			float y_top = y_center - half_w;
			float y_bot = y_center + half_w;
			int y_start = ipart(y_top), y_end = ipart(y_bot);

			if (y_start == y_end) {
				float cov = (y_bot - y_top) * x_weight;
				steep ? plot(y_start, x, cov, t) : plot(x, y_start, cov, t);
				return;
			}
			float cov_top = rfpart(y_top) * x_weight;
			float cov_bot = fpart(y_bot) * x_weight;
			if (steep) {
				plot(y_start, x, cov_top, t);
				for (int y = y_start + 1; y < y_end; ++y) plot(y, x, x_weight, t);
				plot(y_end, x, cov_bot, t);
			}
			else {
				plot(x, y_start, cov_top, t);
				for (int y = y_start + 1; y < y_end; ++y) plot(x, y, x_weight, t);
				plot(x, y_end, cov_bot, t);
			}
			};

		float xend = std::round(x0);
		float yend = y0 + gradient * (xend - x0);
		int xpxl1 = static_cast<int>(xend);
		draw_slice(xpxl1, yend, 1.0f, 0.0f);

		float intery = yend + gradient;

		xend = std::round(x1);
		yend = y1 + gradient * (xend - x1);
		int xpxl2 = static_cast<int>(xend);
		draw_slice(xpxl2, yend, 1.0f, 1.0f);

		float span = static_cast<float>(xpxl2 - xpxl1);
		float inv_span = (span > 0.0f) ? (1.0f / span) : 0.0f;
		for (int x = xpxl1 + 1; x <= xpxl2; ++x) {
			float t = std::clamp((x - xpxl1) * inv_span, 0.0f, 1.0f);
			draw_slice(x, intery, 1.0f, t);
			intery += gradient;
		}
	}

	void ProcessAudio(const audio_sample* interleaved_data, int num_samples, int channels) {
		if (width <= 0 || height <= 0 || num_samples <= 32 || channels < 1) return;

		left_chan.resize(num_samples);
		right_chan.resize(num_samples);
		for (int i = 0; i < num_samples; ++i) {
			left_chan[i] = static_cast<float>(interleaved_data[i * channels]);
			right_chan[i] = static_cast<float>(interleaved_data[i * channels + (channels > 1 ? 1 : 0)]);
		}

		auto it = plans.find(num_samples);
		if (it == plans.end()) {
			if (plans.size() >= 16) plans.clear();
			it = plans.emplace(num_samples, SpectrumPlan(num_samples)).first;
		}
		it->second.Compute(left_chan.data(), right_chan.data(), fft_left, fft_right);

		int bands = (int)fft_left.size();
		if (bands < 2) return;

		x_left_pts.clear(); y_left_pts.clear();
		x_right_pts.clear(); y_right_pts.clear();

		for (int i = 0; i < bands; ++i) {
			float progress = (float)i / (bands - 1);
			float y_pos = (1.0f - std::sqrt(progress)) * (height - 1);
			float max_amplitude = (width / 4.0f);
			float amp_l = std::clamp(std::sqrt(std::sqrt(fft_left[i])) * max_amplitude, 0.0f, max_amplitude);
			float amp_r = std::clamp(std::sqrt(std::sqrt(fft_right[i])) * max_amplitude, 0.0f, max_amplitude);

			x_left_pts.push_back(amp_l);
			y_left_pts.push_back(y_pos);
			x_right_pts.push_back((width - 1) - amp_r);
			y_right_pts.push_back(y_pos);
		}

		InterpolateSpline(x_left_pts, y_left_pts, height * 2, s_x_l, s_y_l);
		InterpolateSpline(x_right_pts, y_right_pts, height * 2, s_x_r, s_y_r);

		if (s_x_l.size() > 1 && s_x_r.size() > 1) {
			size_t count = (std::min)(s_x_l.size(), s_x_r.size());
			for (size_t i = 0; i < count - 1; ++i) {
				BYTE r0, g0, b0, r1, g1, b1;
				GetSpectrumColor((float)i / count, color_scheme, r0, g0, b0);
				GetSpectrumColor((float)(i + 1) / count, color_scheme, r1, g1, b1);
				DrawLineAA(s_x_l[i], s_y_l[i], s_x_l[i + 1], s_y_l[i + 1], r0, g0, b0, r1, g1, b1, 255);
				DrawLineAA(s_x_r[i], s_y_r[i], s_x_r[i + 1], s_y_r[i + 1], r0, g0, b0, r1, g1, b1, 255);
			}
		}

		phase_x_pts.clear(); phase_y_pts.clear();
		int step = (std::max)(1, num_samples / 256);
		float cx = width / 2.0f, cy = height / 2.0f;
		float HalfPiRec = 2.0f / (float)M_PI; // Reciprocal of half pi for scaling sine values to [-1, 1]
		float max_r = (std::min)(cx, cy) * 0.9f; // Scaling radius for the center

		for (int i = 0; i < num_samples; i += step) {
			float L = left_chan[i], R = right_chan[i];
			phase_x_pts.push_back(cx + std::sin((R - L) * HalfPiRec) * cx * 0.6f);
			phase_y_pts.push_back(cy - std::sin((L + R) * HalfPiRec) * cy * 0.9f);
		}

		InterpolateSpline(phase_x_pts, phase_y_pts, num_samples, s_p_x, s_p_y);
		if (s_p_x.size() > 1) {
			auto get_phase_color = [&](float px, float py, BYTE& r, BYTE& g, BYTE& b) {
				float dist_x = std::abs(px - cx) / cx;
				float dist_y = std::abs(py - cy) / cy;
				float dist_center = std::sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy)) / max_r;
				if (color_scheme == SCHEME_FIRE) {
					r = 255;
					g = static_cast<BYTE>(std::clamp((1.0f - dist_center * 0.6f) * 210.0f, 0.0f, 255.0f));
					b = static_cast<BYTE>(std::clamp((1.0f - dist_center) * 140.0f, 0.0f, 255.0f));
				}
				else if (color_scheme == SCHEME_MATRIX_GREEN) {
					r = static_cast<BYTE>(std::clamp((1.0f - dist_center) * 120.0f, 0.0f, 255.0f));
					g = static_cast<BYTE>(std::clamp((0.5f + 0.5f * (1.0f - dist_center)) * 255.0f, 0.0f, 255.0f));
					b = static_cast<BYTE>(std::clamp(dist_x * 110.0f, 0.0f, 255.0f));
				}
				else {
					r = static_cast<BYTE>(std::clamp(dist_y * 255.0f, 0.0f, 255.0f));
					g = static_cast<BYTE>(std::clamp(std::sqrt((std::max)(0.0f, 1.0f - dist_center)) * 255.0f, 0.0f, 255.0f));
					b = static_cast<BYTE>(std::clamp(dist_x * 255.0f, 0.0f, 255.0f));
				}
				};

			BYTE r0, g0, b0, r1, g1, b1;
			get_phase_color(s_p_x[0], s_p_y[0], r0, g0, b0);
			for (size_t i = 0; i < s_p_x.size() - 1; ++i) {
				get_phase_color(s_p_x[i + 1], s_p_y[i + 1], r1, g1, b1);
				DrawLineAA(s_p_x[i], s_p_y[i], s_p_x[i + 1], s_p_y[i + 1], r0, g0, b0, r1, g1, b1, 255);
				r0 = r1; g0 = g1; b0 = b1;
			}
		}
	}

	void DecayBuffer() {
		if (width <= 0 || height <= 0) return;
		float scale = decay_scale;
		auto blend = [scale](const PixelBGRA& tl, const PixelBGRA& tr, const PixelBGRA& bl, const PixelBGRA& br,
			const PixelBGRA& t2, const PixelBGRA& b2, const PixelBGRA& l2, const PixelBGRA& r2, PixelBGRA& out) {
				int raw_r = (tl.r + tr.r + bl.r + br.r) / 8 + (t2.r + b2.r + l2.r + r2.r) / 8;
				int raw_g = (tl.g + tr.g + bl.g + br.g) / 8 + (t2.g + b2.g + l2.g + r2.g) / 8;
				int raw_b = (tl.b + tr.b + bl.b + br.b) / 8 + (t2.b + b2.b + l2.b + r2.b) / 8;
				int raw_a = (tl.a + tr.a + bl.a + br.a) / 10 + (t2.a + b2.a + l2.a + r2.a) / 12;
				out.r = (BYTE)std::clamp(static_cast<int>(raw_r * scale), 0, 255);
				out.g = (BYTE)std::clamp(static_cast<int>(raw_g * scale), 0, 255);
				out.b = (BYTE)std::clamp(static_cast<int>(raw_b * scale), 0, 255);
				out.a = (BYTE)std::clamp(static_cast<int>(raw_a * scale), 0, 255);
			};

		pool.Run(height, [&](int y0, int y1) {
			for (int y = y0; y < y1; ++y) {
				const PixelBGRA* row = &internal_buffer[static_cast<size_t>(y) * width];
				const PixelBGRA* up1 = &internal_buffer[static_cast<size_t>(std::clamp(y - 1, 0, height - 1)) * width];
				const PixelBGRA* up2 = &internal_buffer[static_cast<size_t>(std::clamp(y - 2, 0, height - 1)) * width];
				const PixelBGRA* dn1 = &internal_buffer[static_cast<size_t>(std::clamp(y + 1, 0, height - 1)) * width];
				const PixelBGRA* dn2 = &internal_buffer[static_cast<size_t>(std::clamp(y + 2, 0, height - 1)) * width];
				PixelBGRA* out = &next_buffer[static_cast<size_t>(y) * width];

				for (int x = 0; x < width; ++x) {
					int l1 = std::clamp(x - 1, 0, width - 1), l2 = std::clamp(x - 2, 0, width - 1);
					int r1 = std::clamp(x + 1, 0, width - 1), r2 = std::clamp(x + 2, 0, width - 1);
					blend(up1[l1], up1[r1], dn1[l1], dn1[r1], up2[x], dn2[x], row[l2], row[r2], out[x]);
				}
			}
			});
		internal_buffer.swap(next_buffer);
	}
};

static const GUID guid_ultravis_element =
{ 0x7e2611b8, 0x9b3e, 0x4169, { 0xab, 0x99, 0x5b, 0x57, 0xb6, 0xd7, 0xc8, 0x4f } };

class CUltraVisCanvas : public CWindowImpl<CUltraVisCanvas>, public IUltraVisConfigListener {
	visualisation_stream_v2::ptr m_vis_stream;
	UltraVisRenderer m_renderer;

	HDC m_memDC = nullptr;
	HBITMAP m_dib = nullptr;
	void* m_dib_bits = nullptr;
	int m_dib_w = 0, m_dib_h = 0;

	bool m_is_popup = false;
	bool m_is_fullscreen = false;
	WINDOWPLACEMENT m_saved_placement = { sizeof(WINDOWPLACEMENT) };
	DWORD m_saved_style = 0;
	DWORD m_saved_ex_style = 0;
	CUltraVisCanvas* m_fullscreen_clone = nullptr;
	CUltraVisCanvas* m_owner_embedded = nullptr;

	double m_window_seconds = 1.0 / 60.0;
	static constexpr UINT_PTR TIMER_ID = 1;

public:
	DECLARE_WND_CLASS_EX(TEXT("{7E2611B8-9B3E-4169-AB99-5B57B6D7C84F}"), CS_DBLCLKS, (-1));

	explicit CUltraVisCanvas(bool is_popup = false, CUltraVisCanvas* owner_embedded = nullptr)
		: m_is_popup(is_popup), m_owner_embedded(owner_embedded) {
	}

	~CUltraVisCanvas() override {
		if (m_fullscreen_clone && m_fullscreen_clone->IsWindow()) {
			m_fullscreen_clone->DestroyWindow();
		}
	}

	void NotifyFullscreenClosed() { m_fullscreen_clone = nullptr; }

	void OnConfigChanged() override {
		float thickness = std::clamp((int)cfg_line_thickness_x10, 2, 200) / 10.0f;
		int fps = std::clamp((int)cfg_target_fps, 15, 144);
		int decay = std::clamp((int)cfg_decay_percent, 50, 120);
		int scheme = (int)cfg_color_scheme;

		m_renderer.ApplySettings(thickness, decay, scheme);
		m_window_seconds = 1.0 / static_cast<double>(fps);

		if (IsWindow()) {
			KillTimer(TIMER_ID);
			UINT interval = (std::max)(1u, static_cast<UINT>(1000 / fps));
			SetTimer(TIMER_ID, interval);
		}
	}

	void ToggleFullscreen() {
		if (!m_is_popup) {
			if (m_fullscreen_clone && m_fullscreen_clone->IsWindow()) {
				m_fullscreen_clone->DestroyWindow();
				m_fullscreen_clone = nullptr;
				return;
			}
			HMONITOR mon = MonitorFromWindow(m_hWnd, MONITOR_DEFAULTTONEAREST);
			MONITORINFO mi = { sizeof(MONITORINFO) };
			GetMonitorInfo(mon, &mi);

			m_fullscreen_clone = new CUltraVisCanvas(true, this);
			m_fullscreen_clone->Create(nullptr, mi.rcMonitor, TEXT("Ultra Visualizer"),
				WS_POPUP | WS_VISIBLE | WS_CLIPCHILDREN, WS_EX_TOPMOST);
			m_fullscreen_clone->m_is_fullscreen = true;
			m_fullscreen_clone->SetFocus();
			return;
		}

		if (!m_is_fullscreen) {
			m_saved_style = GetWindowLong(GWL_STYLE);
			m_saved_ex_style = GetWindowLong(GWL_EXSTYLE);
			GetWindowPlacement(&m_saved_placement);

			HMONITOR mon = MonitorFromWindow(m_hWnd, MONITOR_DEFAULTTONEAREST);
			MONITORINFO mi = { sizeof(MONITORINFO) };
			GetMonitorInfo(mon, &mi);

			SetWindowLong(GWL_STYLE, (m_saved_style & ~WS_OVERLAPPEDWINDOW) | WS_POPUP);
			SetWindowLong(GWL_EXSTYLE, m_saved_ex_style | WS_EX_TOPMOST);
			SetWindowPos(HWND_TOPMOST, mi.rcMonitor.left, mi.rcMonitor.top,
				mi.rcMonitor.right - mi.rcMonitor.left,
				mi.rcMonitor.bottom - mi.rcMonitor.top,
				SWP_FRAMECHANGED | SWP_SHOWWINDOW);
			m_is_fullscreen = true;
		}
		else {
			if (m_owner_embedded) {
				DestroyWindow();
				return;
			}
			SetWindowLong(GWL_STYLE, m_saved_style);
			SetWindowLong(GWL_EXSTYLE, m_saved_ex_style);
			SetWindowPlacement(&m_saved_placement);
			SetWindowPos(HWND_NOTOPMOST, 0, 0, 0, 0,
				SWP_NOMOVE | SWP_NOSIZE | SWP_FRAMECHANGED | SWP_SHOWWINDOW);
			m_is_fullscreen = false;
		}
	}

	BEGIN_MSG_MAP(CUltraVisCanvas)
		MSG_WM_CREATE(OnCreate)
		MSG_WM_DESTROY(OnDestroy)
		MSG_WM_SIZE(OnSize)
		MSG_WM_TIMER(OnTimer)
		MSG_WM_PAINT(OnPaint)
		MSG_WM_ERASEBKGND(OnEraseBkgnd)
		MSG_WM_LBUTTONDBLCLK(OnLButtonDblClk)
		MSG_WM_KEYDOWN(OnKeyDown)
		MSG_WM_SYSKEYDOWN(OnSysKeyDown)
		MSG_WM_RBUTTONUP(OnRButtonUp)
	END_MSG_MAP()

	void OnFinalMessage(HWND) override {
		if (m_owner_embedded) m_owner_embedded->NotifyFullscreenClosed();
		if (m_is_popup) delete this;
	}

private:
	void EnsureDIB(int w, int h) {
		if (w <= 0 || h <= 0 || (w == m_dib_w && h == m_dib_h)) return;
		if (m_dib) { DeleteObject(m_dib); m_dib = nullptr; }
		if (!m_memDC) m_memDC = CreateCompatibleDC(nullptr);

		BITMAPINFO bmi = {};
		bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
		bmi.bmiHeader.biWidth = w;
		bmi.bmiHeader.biHeight = -h;
		bmi.bmiHeader.biPlanes = 1;
		bmi.bmiHeader.biBitCount = 32;
		bmi.bmiHeader.biCompression = BI_RGB;

		m_dib = CreateDIBSection(m_memDC, &bmi, DIB_RGB_COLORS, &m_dib_bits, nullptr, 0);
		SelectObject(m_memDC, m_dib);
		m_dib_w = w;
		m_dib_h = h;
	}

	int OnCreate(LPCREATESTRUCT) {
		static_api_ptr_t<visualisation_manager>()->create_stream(m_vis_stream, visualisation_manager::KStreamFlagNewFFT);
		m_vis_stream->set_channel_mode(visualisation_stream_v2::channel_mode_default);
		RegisterConfigListener(this);
		OnConfigChanged();
		return 0;
	}

	void OnDestroy() {
		UnregisterConfigListener(this);
		KillTimer(TIMER_ID);
		m_vis_stream.release();
		if (m_dib) { DeleteObject(m_dib); m_dib = nullptr; }
		if (m_memDC) { DeleteDC(m_memDC); m_memDC = nullptr; }
	}

	void OnSize(UINT, CSize size) {
		m_renderer.Resize(size.cx, size.cy);
		EnsureDIB(size.cx, size.cy);
	}

	BOOL OnEraseBkgnd(CDCHandle) { return TRUE; }

	void OnLButtonDblClk(UINT, CPoint) { ToggleFullscreen(); }

	void OnKeyDown(UINT nChar, UINT, UINT) {
		if (nChar == VK_ESCAPE && m_is_fullscreen) {
			ToggleFullscreen();
		}
	}

	void OnSysKeyDown(UINT nChar, UINT, UINT lParam) {
		if (nChar == VK_RETURN && (lParam & (1 << 29))) {
			ToggleFullscreen();
		}
		else {
			SetMsgHandled(FALSE);
		}
	}

	void OnRButtonUp(UINT, CPoint pt) {
		ClientToScreen(&pt);
		CMenu menu;
		menu.CreatePopupMenu();
		menu.AppendMenu(MF_STRING, (UINT_PTR)1, m_is_fullscreen ? TEXT("Exit Fullscreen\tEsc") : TEXT("Enter Fullscreen\tDouble Click"));
		menu.AppendMenu(MF_SEPARATOR, (UINT_PTR)0, (LPCTSTR)nullptr);
		menu.AppendMenu(MF_STRING, (UINT_PTR)2, TEXT("Preferences..."));
		int cmd = menu.TrackPopupMenu(TPM_RETURNCMD | TPM_RIGHTBUTTON, pt.x, pt.y, m_hWnd);
		if (cmd == 1) {
			ToggleFullscreen();
		}
		else if (cmd == 2) {
			if (m_is_fullscreen) ToggleFullscreen();
			static_api_ptr_t<ui_control>()->show_preferences(guid_ultravis_prefpage);
		}
	}

	void OnTimer(UINT_PTR id) {
		if (id != TIMER_ID || !m_vis_stream.is_valid()) return;

		double playback_time = 0.0;
		if (m_vis_stream->get_absolute_time(playback_time)) {
			audio_chunk_impl_temporary chunk;
			if (m_vis_stream->get_chunk_absolute(chunk, playback_time - m_window_seconds, m_window_seconds)) {
				m_renderer.ProcessAudio(chunk.get_data(), (int)chunk.get_sample_count(), chunk.get_channels());
			}
		}
		Invalidate(FALSE);
	}

	void OnPaint(CDCHandle) {
		CPaintDC dc(m_hWnd);
		int w = m_renderer.GetWidth();
		int h = m_renderer.GetHeight();
		if (w <= 0 || h <= 0 || !m_dib_bits) return;

		const PixelBGRA* src = m_renderer.GetBuffer();
		PixelBGRA* dst = static_cast<PixelBGRA*>(m_dib_bits);

		m_renderer.GetPool().Run(h, [&](int y0, int y1) {
			for (int y = y0; y < y1; ++y) {
				size_t offset = static_cast<size_t>(y) * w;
				for (int x = 0; x < w; ++x) {
					const PixelBGRA& p = src[offset + x];
					uint32_t a = p.a;
					dst[offset + x] = PixelBGRA{
						static_cast<BYTE>((p.b * a) / 255),
						static_cast<BYTE>((p.g * a) / 255),
						static_cast<BYTE>((p.r * a) / 255),
						255
					};
				}
			}
			});

		BitBlt(dc, 0, 0, w, h, m_memDC, 0, 0, SRCCOPY);
		m_renderer.DecayBuffer();
	}
};

class CUltraVisPrefDialog : public CWindowImpl<CUltraVisPrefDialog>, public preferences_page_instance {
	preferences_page_callback::ptr m_callback;
	fb2k::CDarkModeHooks m_dark;
	bool m_dirty = false;

	enum {
		IDC_SLIDER_THICKNESS = 1001,
		IDC_LABEL_THICKNESS = 1002,
		IDC_SLIDER_FPS = 1003,
		IDC_LABEL_FPS = 1004,
		IDC_SLIDER_DECAY = 1005,
		IDC_LABEL_DECAY = 1006,
		IDC_COMBO_SCHEME = 1007
	};

public:
	DECLARE_WND_CLASS_EX(TEXT("{5A8C91E2-77B1-4F3A-9C12-88D0E4F12A34}"), 0, COLOR_BTNFACE);

	explicit CUltraVisPrefDialog(preferences_page_callback::ptr callback) : m_callback(callback) {}

	// Wird von preferences_page_impl<CUltraVisPrefDialog> automatisch aufgerufen
	HWND Create(HWND hParent) {
		RECT rc = { 0, 0, 420, 260 };
		return CWindowImpl<CUltraVisPrefDialog>::Create(
			hParent, rc, nullptr,
			WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN,
			WS_EX_CONTROLPARENT
		);
	}

	HWND get_wnd() override { return m_hWnd; }

	t_uint32 get_state() override {
		t_uint32 state = preferences_state::resettable | preferences_state::dark_mode_supported;
		if (m_dirty) state |= preferences_state::changed;
		return state;
	}

	void apply() override {
		int thick = (int)SendDlgItemMessage(IDC_SLIDER_THICKNESS, TBM_GETPOS, 0, 0);
		int fps = (int)SendDlgItemMessage(IDC_SLIDER_FPS, TBM_GETPOS, 0, 0);
		int decay = (int)SendDlgItemMessage(IDC_SLIDER_DECAY, TBM_GETPOS, 0, 0);
		int sch = (int)SendDlgItemMessage(IDC_COMBO_SCHEME, CB_GETCURSEL, 0, 0);

		cfg_line_thickness_x10 = std::clamp(thick, 2, 100);
		cfg_target_fps = std::clamp(fps, 15, 144);
		cfg_decay_percent = std::clamp(decay, 50, 115);
		cfg_color_scheme = std::clamp(sch, 0, 3);

		m_dirty = false;
		m_callback->on_state_changed();
		NotifyConfigListeners();
	}

	void reset() override {
		SendDlgItemMessage(IDC_SLIDER_THICKNESS, TBM_SETPOS, TRUE, 20);
		SendDlgItemMessage(IDC_SLIDER_FPS, TBM_SETPOS, TRUE, 60);
		SendDlgItemMessage(IDC_SLIDER_DECAY, TBM_SETPOS, TRUE, 100);
		SendDlgItemMessage(IDC_COMBO_SCHEME, CB_SETCURSEL, SCHEME_RAINBOW, 0);
		UpdateValueLabels();
		OnChanged();
	}

	BEGIN_MSG_MAP(CUltraVisPrefDialog)
		MSG_WM_CREATE(OnCreate)
		MSG_WM_ERASEBKGND(OnEraseBkgnd)
		MSG_WM_HSCROLL(OnHScroll)
		COMMAND_HANDLER_EX(IDC_COMBO_SCHEME, CBN_SELCHANGE, OnComboChange)
	END_MSG_MAP()

private:
	void OnChanged() {
		m_dirty = true;
		m_callback->on_state_changed();
	}

	void UpdateValueLabels() {
		int thick = (int)SendDlgItemMessage(IDC_SLIDER_THICKNESS, TBM_GETPOS, 0, 0);
		int fps = (int)SendDlgItemMessage(IDC_SLIDER_FPS, TBM_GETPOS, 0, 0);
		int decay = (int)SendDlgItemMessage(IDC_SLIDER_DECAY, TBM_GETPOS, 0, 0);

		TCHAR buf[64];
		_stprintf_s(buf, TEXT("%.1f px"), thick / 10.0);
		SetDlgItemText(IDC_LABEL_THICKNESS, buf);

		_stprintf_s(buf, TEXT("%d FPS"), fps);
		SetDlgItemText(IDC_LABEL_FPS, buf);

		_stprintf_s(buf, TEXT("%d %%"), decay);
		SetDlgItemText(IDC_LABEL_DECAY, buf);
	}

	int OnCreate(LPCREATESTRUCT) {
		// Common Controls (Trackbar / Slider) sicherheitshalber initialisieren
		INITCOMMONCONTROLSEX icc = { sizeof(INITCOMMONCONTROLSEX), ICC_BAR_CLASSES | ICC_STANDARD_CLASSES };
		InitCommonControlsEx(&icc);

		HFONT hFont = (HFONT)GetStockObject(DEFAULT_GUI_FONT);
		auto makeCtrl = [&](LPCTSTR cls, LPCTSTR text, DWORD style, int x, int y, int w, int h, int id) {
			HWND hw = CreateWindowEx(
				0, cls, text, WS_CHILD | WS_VISIBLE | style,
				x, y, w, h, m_hWnd, (HMENU)(INT_PTR)id, core_api::get_my_instance(), nullptr
			);
			::SendMessage(hw, WM_SETFONT, (WPARAM)hFont, FALSE);
			return hw;
			};

		// 1. Line thickness
		makeCtrl(WC_STATIC, TEXT("Line thickness:"), SS_LEFT, 16, 20, 120, 20, 0);
		HWND sThick = makeCtrl(TRACKBAR_CLASS, TEXT(""), TBS_HORZ | TBS_AUTOTICKS | WS_TABSTOP, 140, 16, 190, 28, IDC_SLIDER_THICKNESS);
		::SendMessage(sThick, TBM_SETRANGE, TRUE, MAKELPARAM(2, 100));
		::SendMessage(sThick, TBM_SETTICFREQ, 10, 0);
		::SendMessage(sThick, TBM_SETPOS, TRUE, std::clamp((int)cfg_line_thickness_x10, 2, 100));
		makeCtrl(WC_STATIC, TEXT("2.0 px"), SS_LEFT, 340, 20, 70, 20, IDC_LABEL_THICKNESS);

		// 2. Target frame rate (FPS)
		makeCtrl(WC_STATIC, TEXT("Target frame rate:"), SS_LEFT, 16, 60, 120, 20, 0);
		HWND sFps = makeCtrl(TRACKBAR_CLASS, TEXT(""), TBS_HORZ | TBS_AUTOTICKS | WS_TABSTOP, 140, 56, 190, 28, IDC_SLIDER_FPS);
		::SendMessage(sFps, TBM_SETRANGE, TRUE, MAKELPARAM(15, 144));
		::SendMessage(sFps, TBM_SETTICFREQ, 15, 0);
		::SendMessage(sFps, TBM_SETPOS, TRUE, std::clamp((int)cfg_target_fps, 15, 144));
		makeCtrl(WC_STATIC, TEXT("60 FPS"), SS_LEFT, 340, 60, 70, 20, IDC_LABEL_FPS);

		// 3. Liquid Decay Factor
		makeCtrl(WC_STATIC, TEXT("Liquid Decay Factor:"), SS_LEFT, 16, 100, 120, 20, 0);
		HWND sDecay = makeCtrl(TRACKBAR_CLASS, TEXT(""), TBS_HORZ | TBS_AUTOTICKS | WS_TABSTOP, 140, 96, 190, 28, IDC_SLIDER_DECAY);
		::SendMessage(sDecay, TBM_SETRANGE, TRUE, MAKELPARAM(50, 115));
		::SendMessage(sDecay, TBM_SETTICFREQ, 10, 0);
		::SendMessage(sDecay, TBM_SETPOS, TRUE, std::clamp((int)cfg_decay_percent, 50, 115));
		makeCtrl(WC_STATIC, TEXT("100 %"), SS_LEFT, 340, 100, 70, 20, IDC_LABEL_DECAY);

		// 4. Color scheme
		makeCtrl(WC_STATIC, TEXT("Color scheme:"), SS_LEFT, 16, 142, 120, 20, 0);
		HWND cb = makeCtrl(WC_COMBOBOX, TEXT(""), CBS_DROPDOWNLIST | WS_TABSTOP, 140, 138, 190, 140, IDC_COMBO_SCHEME);
		::SendMessage(cb, CB_ADDSTRING, 0, (LPARAM)TEXT("Rainbow (Original)"));
		::SendMessage(cb, CB_ADDSTRING, 0, (LPARAM)TEXT("Cyan / Magenta"));
		::SendMessage(cb, CB_ADDSTRING, 0, (LPARAM)TEXT("Fire / Embers"));
		::SendMessage(cb, CB_ADDSTRING, 0, (LPARAM)TEXT("Matrix-Green"));
		::SendMessage(cb, CB_SETCURSEL, std::clamp((int)cfg_color_scheme, 0, 3), 0);

		UpdateValueLabels();
		m_dark.AddDialogWithControls(*this);
		return 0;
	}

	BOOL OnEraseBkgnd(CDCHandle dc) {
		CRect rc;
		GetClientRect(&rc);
		if (fb2k::isDarkMode()) {
			// Standard-Dark-Mode-Hintergrundfarbe von foobar2000 / libPPUI
			CBrush br;
			br.CreateSolidBrush(RGB(32, 32, 32));
			dc.FillRect(&rc, br);
		}
		else {
			dc.FillRect(&rc, (HBRUSH)(COLOR_BTNFACE + 1));
		}
		return TRUE;
	}

	void OnHScroll(UINT, UINT, CScrollBar) {
		UpdateValueLabels();
		OnChanged();
	}

	void OnComboChange(UINT, int, CWindow) {
		OnChanged();
	}
};


class CUltraVisPrefPage : public preferences_page_impl<CUltraVisPrefDialog> {
public:
	const char* get_name() override { return "Ultra Visualizer"; }
	GUID get_guid() override { return guid_ultravis_prefpage; }
	GUID get_parent_guid() override { return preferences_page::guid_display; }
};

static preferences_page_factory_t<CUltraVisPrefPage> g_ultravis_pref_page_factory;

class CUltraVisUIElement : public ui_element_instance, public CUltraVisCanvas {
	ui_element_instance_callback_ptr m_callback;

public:
	CUltraVisUIElement(ui_element_config::ptr, ui_element_instance_callback_ptr callback)
		: CUltraVisCanvas(false), m_callback(callback) {
	}

	void initialize_window(HWND parent) {
		Create(parent, nullptr, nullptr, WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_CLIPCHILDREN);
	}

	HWND get_wnd() override { return m_hWnd; }
	void set_configuration(ui_element_config::ptr) override {}
	ui_element_config::ptr get_configuration() override { return ui_element_config::g_create_empty(guid_ultravis_element); }
	static GUID g_get_guid() { return guid_ultravis_element; }
	static GUID g_get_subclass() { return ui_element_subclass_playback_visualisation; }
	static void g_get_name(pfc::string_base& out) { out = "Ultra Visualizer"; }
	static ui_element_config::ptr g_get_default_configuration() { return ui_element_config::g_create_empty(guid_ultravis_element); }
	static const char* g_get_description() { return "Spline spectrum analyzer and phase visualizer with liquid trail decay."; }
};

class ui_element_ultravis : public ui_element_impl<CUltraVisUIElement> {};
static service_factory_single_t<ui_element_ultravis> g_ui_element_ultravis_factory;

static const GUID guid_ultravis_menu_cmd =
{ 0x9b4e12c3, 0x5d2e, 0x4f90, { 0xac, 0x23, 0x88, 0x5b, 0x21, 0x66, 0xad, 0x12 } };

class mainmenu_ultravis : public mainmenu_commands {
public:
	t_uint32 get_command_count() override { return 1; }
	GUID get_command(t_uint32) override { return guid_ultravis_menu_cmd; }
	void get_name(t_uint32, pfc::string_base& out) override { out = "Ultra Visualizer"; }
	bool get_description(t_uint32, pfc::string_base& out) override {
		out = "Open Ultra Visualizer in separate window (double-click for fullscreen).";
		return true;
	}
	GUID get_parent() override { return mainmenu_groups::view_visualisations; }

	void execute(t_uint32, service_ptr_t<service_base>) override {
		RECT rc = { 100, 100, 900, 600 };
		auto* popup = new CUltraVisCanvas(true);
		popup->Create(core_api::get_main_window(), rc, TEXT("Ultra Visualizer"),
			WS_OVERLAPPEDWINDOW | WS_VISIBLE | WS_CLIPCHILDREN);
	}
};

static mainmenu_commands_factory_t<mainmenu_ultravis> g_mainmenu_ultravis_factory;

CAppModule _Module;

DECLARE_COMPONENT_VERSION(
	"Ultra Visualizer",
	"0.5.0",
	"Spline Spectrum & Phase Visualizer ported from UltraVisualizerMT plugin for AviSynth+"
);
VALIDATE_COMPONENT_FILENAME("foo_vis_ultravis.dll");
