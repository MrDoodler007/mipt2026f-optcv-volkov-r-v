import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import cv2
    from pathlib import Path
    from scipy.optimize import minimize
    import matplotlib.pyplot as plt

    return Path, cv2, minimize, np, plt


@app.cell
def _(np):
    # def correlate_imgs(img1, img2, offset=0.1):

    #     img = img1[
    #         int(offset * img1.shape[0]) : int((1-offset) * img1.shape[0]),
    #         int(offset * img1.shape[1]) : int((1-offset) * img1.shape[1])
    #     ] * img2[
    #         int(offset * img2.shape[0]) : int((1-offset) * img2.shape[0]),
    #         int(offset * img2.shape[1]) : int((1-offset) * img2.shape[1])
    #     ]
    #     score = np.sum(img)
    #     return (img1.shape[0] * img1.shape[1]) - score
    def correlate_imgs(img1, img2, offset=0.1):
        # если цветные — переводим в grayscale
        if img1.ndim == 3:
            img1 = img1[..., :3].astype(np.float64).mean(axis=2)
        if img2.ndim == 3:
            img2 = img2[..., :3].astype(np.float64).mean(axis=2)

        h = min(img1.shape[0], img2.shape[0])
        w = min(img1.shape[1], img2.shape[1])

        h0, h1 = int(offset * h), int((1 - offset) * h)
        w0, w1 = int(offset * w), int((1 - offset) * w)

        a = img1[h0:h1, w0:w1].astype(np.float64).ravel()
        b = img2[h0:h1, w0:w1].astype(np.float64).ravel()

        a = a - a.mean()
        b = b - b.mean()

        ncc = (a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-8)
        return 1.0 - ncc   # 0 = идеальное совпадение, 2 = полная антикорреляция

    return (correlate_imgs,)


@app.cell
def _(np, npt):
    def create_transform(tx: float, ty: float, s: float, theta: float, g: float, h: float) -> npt.NDArray[np.float32]:
        """
        Create projective transform matrix with given parameters.

        ## Params
        `tx` X translation in pixels.\n
        `ty` Y translation in pixels.\n
        `s` Scale. Must be non-zero positive.\n
        `theta` Rotation angle in radian, counterclockwise.\n
        `g` and `h` are projective parameters. Should be << 1 for 'weak projective' assumption.

        ## Return
        NDArray[np.float32] with shape (3, 3):\n
        ┌ s\\*cos_t, -s\\*sin_t,  tx  ┐\n
        │ s\\*sin_t,  s\\*cos_t,  ty  │\n
        └ g,         h,         1   ┘\n
        """
        assert s > 0, "Scale must be non-zero positive"
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        matrix = np.array(
            [[s*cos_t, -s*sin_t,  tx],
             [s*sin_t,  s*cos_t,  ty],
             [g,        h,        1]],
             dtype=np.float32
        )
        return matrix

    return (create_transform,)


@app.cell
def _(correlate_imgs, create_transform, cv2):
    def opt_func(_x, _img, _img_ref):
        _H = create_transform(_x[0], _x[1], _x[2], _x[3], _x[4], _x[5])

        _img = cv2.warpPerspective(
            _img,
            _H,
            _img_ref.shape
        )
        _score = correlate_imgs(_img_ref, _img)
        return _score

    return (opt_func,)


@app.cell
def _(Path, create_transform, cv2, minimize, np, opt_func):
    DIR_PY_FILE = Path(__file__).resolve().parent
    DATA_DIR = DIR_PY_FILE / "gen_data"
    RESULT_DIR = Path("ImageRegistration/results")

    BORDER = 100

    data_packet_dir = DATA_DIR / "1"
    scan_img_path = data_packet_dir / "scan.png"
    assert scan_img_path.exists()

    scan = cv2.imread(scan_img_path, cv2.IMREAD_GRAYSCALE)
    scan_height, scan_width = scan.shape
    array_imgs = []

    for i in range(3):
        ch_img = scan[scan_height * i // 3 + BORDER:scan_height * (i + 1) // 3 - BORDER, BORDER:scan_width - BORDER]
        array_imgs.append(ch_img)

    param1 = np.array([0, 0, 1, 0, 0, 0])
    param2 = np.array([0, 0, 1, 0, 0, 0])
    bounds = ((-100, 100), (-100, 100), (0.3, 1), (-0.2, 0.2), (-0.0001, 0.0001), (-0.0001, 0.0001))

    # for i in range(5):
    img_ref = array_imgs[1]
    img1, img2 = array_imgs[0], array_imgs[2]

    res1 = minimize(opt_func, param1, args=(img1, img_ref), bounds=bounds, method='Nelder-Mead', options={'ftol': 1e-10})
    res2 = minimize(opt_func, param2, args=(img2, img_ref), bounds=bounds, method='Nelder-Mead', options={'ftol': 1e-10})
    param1 = res1.x
    param2 = res2.x
    # print(f"Iter: {i:2d},  Corr BG: {res1.fun:12.0f},  Corr RG: {res2.fun:12.0f}")
    print(f"res1 = {res1}")
    print(f"res2 = {res2}")


    H1_img2ref = create_transform(param1[0], param1[1], param1[2], param1[3], param1[4], param1[5])
    H2_img2ref = create_transform(param2[0], param2[1], param2[2], param2[3], param2[4], param2[5])
    print(f"param1 = {param1}")
    print(f"param2 = {param2}")

    img1 = cv2.warpPerspective(
        img1,
        H1_img2ref,
        img_ref.shape
    )
    img2 = cv2.warpPerspective(
        img2,
        H2_img2ref,
        img_ref.shape
    )
    return array_imgs, img1, img2, img_ref


@app.cell
def _(array_imgs, plt):

    # res_img = np.transpose(np.array(array_imgs), (1, 2, 0))
    # rgb_img = cv2.cvtColor(res_img, cv2.COLOR_RGB2BGR)
    _fig1, (_ax11, _ax12, _ax13) = plt.subplots(1, 3, figsize=(12, 4))
    _ax11.imshow(array_imgs[0], cmap='gray')
    _ax11.grid(True)
    _ax11.set_title("Было B")
    _ax12.imshow(array_imgs[1], cmap='gray')
    _ax12.grid(True)
    _ax12.set_title("Было G")
    _ax13.imshow(array_imgs[2], cmap='gray')
    _ax13.grid(True)
    _ax13.set_title("Было R")

    return


@app.cell
def _(array_imgs, img1, img2, plt):

    _fig2, (_ax21, _ax22, _ax23) = plt.subplots(1, 3, figsize=(12, 4))
    _ax21.imshow(img1, cmap='gray')
    _ax21.grid(True)
    _ax21.set_title("Стало B")
    _ax22.imshow(array_imgs[1], cmap='gray')
    _ax22.grid(True)
    _ax22.set_title("Стало G")
    _ax23.imshow(img2, cmap='gray')
    _ax23.grid(True)
    _ax23.set_title("Стало R")
    return


@app.cell
def _(array_imgs, cv2, img1, img2, img_ref, np, plt):
    fig2, (ax21, ax22) = plt.subplots(1, 2, figsize=(12, 4))

    res_img_before = np.transpose(np.array(array_imgs), (1, 2, 0))
    rgb_img_before = cv2.cvtColor(res_img_before, cv2.COLOR_RGB2BGR)
    ax21.imshow(rgb_img_before)
    ax21.set_title("Было до регистрации")

    res_img_after = np.transpose(np.array([img1, img_ref, img2]), (1, 2, 0))
    rgb_img_after = cv2.cvtColor(res_img_after, cv2.COLOR_RGB2BGR)
    ax22.imshow(rgb_img_after)
    ax22.set_title("Стало после регистрации")
    return


if __name__ == "__main__":
    app.run()
