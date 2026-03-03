import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt
import time
from skimage.metrics import peak_signal_noise_ratio as psnr

# ================= LOAD IMAGE =================
img_natural = cv2.imread('image3.jpeg')
img_noise = cv2.imread('image4.jpeg')

if img_natural is None or img_noise is None:
    raise FileNotFoundError("Pastikan image3.jpeg dan image4.jpeg ada!")

img_natural = cv2.cvtColor(img_natural, cv2.COLOR_BGR2RGB)
img_noise = cv2.cvtColor(img_noise, cv2.COLOR_BGR2RGB)

shape_nat = img_natural.shape[:2]
shape_noise = img_noise.shape[:2]

# ================= FFT =================
def fft_rgb(img):
    fshift_channels, mag, phase = [], [], []
    for i in range(3):
        f = np.fft.fft2(img[:,:,i])
        fshift = np.fft.fftshift(f)
        fshift_channels.append(fshift)
        mag.append(np.abs(fshift))
        phase.append(np.angle(fshift))
    return fshift_channels, mag, phase

def recon_phase_only(phase_channels):
    result = []
    for ph in phase_channels:
        comp = np.exp(1j*ph)
        img_back = np.fft.ifft2(np.fft.ifftshift(comp))
        result.append(np.abs(img_back))
    return np.clip(np.stack(result, axis=2),0,255)

def recon_mag_only(mag_channels):
    result = []
    for mag in mag_channels:
        img_back = np.fft.ifft2(np.fft.ifftshift(mag))
        result.append(np.abs(img_back))
    return np.clip(np.stack(result, axis=2),0,255)

# ================= FILTER =================
def ideal_lowpass(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows//2 , cols//2
    Y, X = np.ogrid[:rows, :cols]
    mask = ((Y-crow)**2 + (X-ccol)**2) <= cutoff**2
    return mask.astype(float)

def gaussian_lowpass(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows//2 , cols//2
    Y, X = np.ogrid[:rows, :cols]
    d2 = (Y-crow)**2 + (X-ccol)**2
    return np.exp(-d2/(2*(cutoff**2)))

def bandpass_filter(shape, low, high):
    return ideal_lowpass(shape, high) - ideal_lowpass(shape, low)

def notch_filter(shape, points, radius=20):
    rows, cols = shape
    mask = np.ones((rows, cols))
    for (x,y) in points:
        cv2.circle(mask, (y,x), radius, 0, -1)
    return mask

def apply_filter_rgb(fshift_channels, mask):
    result = []
    for fshift in fshift_channels:
        filtered = fshift * mask
        img_back = np.fft.ifft2(np.fft.ifftshift(filtered))
        result.append(np.abs(img_back))
    return np.clip(np.stack(result, axis=2),0,255)

# ================= PROCESS FFT =================
start_fft = time.time()
fshift_nat, mag_nat, phase_nat = fft_rgb(img_natural)
fft_time = time.time() - start_fft

phase_only = recon_phase_only(phase_nat)
mag_only = recon_mag_only(mag_nat)

# ================= FILTERING =================
start_filter = time.time()

ideal_lp = apply_filter_rgb(fshift_nat, ideal_lowpass(shape_nat,60))
ideal_hp = apply_filter_rgb(fshift_nat, 1-ideal_lowpass(shape_nat,60))
gauss_lp = apply_filter_rgb(fshift_nat, gaussian_lowpass(shape_nat,50))
gauss_hp = apply_filter_rgb(fshift_nat, 1-gaussian_lowpass(shape_nat,50))
bandpass = apply_filter_rgb(fshift_nat, bandpass_filter(shape_nat,20,80))

filter_time = time.time() - start_filter

fshift_noise, _, _ = fft_rgb(img_noise)
mask_notch = notch_filter(shape_noise, [(100,100),(200,200)], 20)
notch_result = apply_filter_rgb(fshift_noise, mask_notch)

# ================= WAVELET =================
def wavelet_process(img, wavelet):
    coeffs_all = []
    for i in range(3):
        coeffs = pywt.wavedec2(img[:,:,i], wavelet, level=2)
        coeffs_all.append(coeffs)
    return coeffs_all

def wavelet_recon(coeffs_all, wavelet):
    result = []
    for coeffs in coeffs_all:
        recon = pywt.waverec2(coeffs, wavelet)
        result.append(recon)
    return np.clip(np.stack(result, axis=2),0,255)

start_wavelet = time.time()
coeffs_haar = wavelet_process(img_natural,'haar')
recon_haar = wavelet_recon(coeffs_haar,'haar')
coeffs_db4 = wavelet_process(img_natural,'db4')
recon_db4 = wavelet_recon(coeffs_db4,'db4')
wavelet_time = time.time() - start_wavelet

coeffs_LL_only = []
for coeff in coeffs_haar:
    LL, (LH2,HL2,HH2), (LH1,HL1,HH1) = coeff
    zero2 = (np.zeros_like(LH2),np.zeros_like(HL2),np.zeros_like(HH2))
    zero1 = (np.zeros_like(LH1),np.zeros_like(HL1),np.zeros_like(HH1))
    coeffs_LL_only.append((LL,zero2,zero1))

recon_LL_only = wavelet_recon(coeffs_LL_only,'haar')

# ================= VISUALIZATION FUNCTION =================
def show_grid(title, images, cols=4):
    rows = int(np.ceil(len(images) / cols))
    plt.figure(figsize=(18, 8))
    plt.suptitle(title, fontsize=16)

    for i, (img_title, img, cmap) in enumerate(images):
        plt.subplot(rows, cols, i+1)
        if cmap:
            plt.imshow(img, cmap=cmap)
        else:
            plt.imshow(img)
        plt.title(img_title, fontsize=10)
        plt.axis("off")

    plt.tight_layout(rect=[0,0,1,0.95])
    plt.show()

# ================= ORIGINAL (SENDIRI) =================
plt.figure(figsize=(6,5))
plt.imshow(img_natural)
plt.title("Original Image", fontsize=14)
plt.axis("off")
plt.tight_layout()
plt.show()

# ================= GROUP 1 =================
group1 = [
    ("Magnitude Spectrum", np.log(1+mag_nat[0]), 'gray'),
    ("Phase Spectrum", phase_nat[0], 'gray'),
    ("Phase Only", phase_only.astype(np.uint8), None),
    ("Magnitude Only", mag_only.astype(np.uint8), None),
    ("Ideal Lowpass", ideal_lp.astype(np.uint8), None),
    ("Ideal Highpass", ideal_hp.astype(np.uint8), None),
    ("Gaussian Lowpass", gauss_lp.astype(np.uint8), None),
    ("Gaussian Highpass", gauss_hp.astype(np.uint8), None),
]

show_grid("FFT & Frequency Filtering", group1)

# ================= GROUP 2 =================
LL, (LH2,HL2,HH2), _ = coeffs_haar[0]

group2 = [
    ("Bandpass Filter", bandpass.astype(np.uint8), None),
    ("Notch Result", notch_result.astype(np.uint8), None),
    ("Wavelet LL (L2)", LL, 'gray'),
    ("Wavelet LH (L2)", LH2, 'gray'),
    ("Wavelet HL (L2)", HL2, 'gray'),
    ("Wavelet HH (L2)", HH2, 'gray'),
    ("Reconstruction Haar", recon_haar.astype(np.uint8), None),
    ("Reconstruction db4", recon_db4.astype(np.uint8), None),
]

show_grid("Wavelet & Additional Filtering", group2)

# ================= LL ONLY (SENDIRI) =================
plt.figure(figsize=(6,5))
plt.imshow(recon_LL_only.astype(np.uint8))
plt.title("Reconstruction LL Only", fontsize=14)
plt.axis("off")
plt.tight_layout()
plt.show()

# ================= TABEL METRIK (SENDIRI) =================
columns = ["Metode", "PSNR (dB)", "Waktu (s)"]

data = [
    ["Phase Only", f"{psnr(img_natural, phase_only.astype(np.uint8)):.2f}", f"{fft_time:.4f}"],
    ["Magnitude Only", f"{psnr(img_natural, mag_only.astype(np.uint8)):.2f}", f"{fft_time:.4f}"],
    ["Ideal Lowpass", f"{psnr(img_natural, ideal_lp.astype(np.uint8)):.2f}", f"{filter_time:.4f}"],
    ["Gaussian Lowpass", f"{psnr(img_natural, gauss_lp.astype(np.uint8)):.2f}", f"{filter_time:.4f}"],
    ["Wavelet Haar", f"{psnr(img_natural, recon_haar.astype(np.uint8)):.2f}", f"{wavelet_time:.4f}"],
    ["Wavelet db4", f"{psnr(img_natural, recon_db4.astype(np.uint8)):.2f}", f"{wavelet_time:.4f}"],
    ["Wavelet LL Only", f"{psnr(img_natural, recon_LL_only.astype(np.uint8)):.2f}", f"{wavelet_time:.4f}"],
]

fig, ax = plt.subplots(figsize=(10,5))
ax.axis('off')

table = ax.table(cellText=data, colLabels=columns, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 1.5)

plt.title("Perbandingan PSNR dan Waktu Komputasi", fontsize=14, pad=20)
plt.show()