
import numpy as np
from skimage import color
import matplotlib.colors as mcolors

def vector_to_color(angles, magnitudes, method='lab', center='white', max_mag=None,
                    gamma=1.0, lightness=None, chroma=None, value=None, saturation=None):
    """
    Convert vector angles and magnitudes to RGB colors.

    Angle sets the hue. Magnitude, normalized to [0, 1] by max_mag, blends
    from the center color (white or black) at zero magnitude to a full color
    at max_mag. The optional arguments control how quickly that blend happens
    (gamma) and what the full color looks like (lightness/chroma for 'lab',
    value/saturation for 'hsv').

    Parameters
    ----------
    angles : array-like
        Angles of vectors in radians.
    magnitudes : array-like
        Magnitudes of vectors, same shape as angles.
    method : str, optional
        Color space method: 'lab' or 'hsv'. Default is 'lab'. 'lab' gives
        hues of roughly equal perceived brightness; 'hsv' gives the familiar
        rainbow, with some hues (yellow, cyan) much brighter than others.
    center : str, optional
        Color at zero magnitude: 'white' or 'black'. Default is 'white'.
    max_mag : float, optional
        Maximum magnitude for normalization. If None, max(magnitudes) is used.
    gamma : float, optional
        Exponent applied to the normalized magnitude. Values below 1 make
        colors approach full strength at smaller magnitudes, giving less
        washed-out (white center) or murky (black center) maps; values above
        1 do the opposite. Default 1 (linear).
    lightness : float, optional
        'lab' only. Lightness L* of full-magnitude colors, from 0 (black) to
        100 (white). Lower values give deeper, darker colors. Default 55.
    chroma : float, optional
        'lab' only. Chroma (colorfulness) of full-magnitude colors. 0 is grey;
        about 30 is muted, 100 is vivid. Some hues cannot reach high chroma at
        a given lightness and are clipped to the closest displayable color,
        so very high values make hues uneven. Default 100.
    value : float, optional
        'hsv' only. Value (brightness) of full-magnitude colors, from 0
        (black) to 1. Lower values darken the colors. Default 1.
    saturation : float, optional
        'hsv' only. Saturation of full-magnitude colors, from 0 (grey/white)
        to 1 (pure hue). Default 1.

    Returns
    -------
    ndarray
        Array of RGB colors, shape angles.shape + (3,).
    """
    angles = np.array(angles)
    magnitudes = np.array(magnitudes)

    if max_mag is None:
        max_mag = np.max(magnitudes) if magnitudes.size > 0 else 1.0

    # Normalize magnitude [0, 1]
    norm_mag = np.clip(magnitudes / max_mag, 0, 1) ** gamma

    if method == 'lab':
        if value is not None or saturation is not None:
            raise ValueError("value and saturation apply to method='hsv'; use lightness and chroma for 'lab'.")
        return _lab_vector_colors(angles, norm_mag, center,
                                  lightness=55 if lightness is None else lightness,
                                  chroma=100 if chroma is None else chroma)
    elif method == 'hsv':
        if lightness is not None or chroma is not None:
            raise ValueError("lightness and chroma apply to method='lab'; use value and saturation for 'hsv'.")
        return _hsv_vector_colors(angles, norm_mag, center,
                                  value=1 if value is None else value,
                                  saturation=1 if saturation is None else saturation)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'lab' or 'hsv'.")

def _lab_vector_colors(angles, norm_mag, center, lightness=55, chroma=100):
    """
    Generate colors using CIELAB color space.
    Hue is determined by angle.
    Chroma/Lightness depend on magnitude and center color.
    """
    # Lch (Lightness, Chroma, Hue) -> Lab -> RGB

    # Hue in radians
    # skimage.color.lch2lab expects hue in RADIANS, not degrees.
    hue_rad = angles

    if center == 'white':
        # White center: Low mag -> High Lightness, Low Chroma
        # High mag -> lightness, chroma

        # Linear interpolation for Lightness: 100 (white) -> lightness
        L = 100 + (lightness - 100) * norm_mag

        # Linear interpolation for Chroma: 0 (white/grey) -> chroma
        C = chroma * norm_mag

    elif center == 'black':
        # Black center: Low mag -> Low Lightness, Low Chroma
        # High mag -> lightness, chroma

        # Linear interpolation for Lightness: 0 (black) -> lightness
        L = lightness * norm_mag

        # Linear interpolation for Chroma: 0 (black/grey) -> chroma
        C = chroma * norm_mag

    else:
        raise ValueError(f"Unknown center '{center}'. Use 'white' or 'black'.")

    # Construct discrete Lch array
    # Lch shape: (N, 3) -> L, c, h
    lch = np.stack([L, C, hue_rad], axis=-1)

    # Convert to Lab
    # skimage.color.lch2lab takes Lch (L, C, h) and returns Lab
    lab_cart = color.lch2lab(lch)

    # Convert Lab to RGB
    rgb = color.lab2rgb(lab_cart)

    # Clip to [0, 1] just in case of out-of-gamut colors
    rgb = np.clip(rgb, 0, 1)

    return rgb

def _hsv_vector_colors(angles, norm_mag, center, value=1, saturation=1):
    """
    Generate colors using HSV color space.
    """
    # Hue: 0 to 1
    H = (angles % (2 * np.pi)) / (2 * np.pi)

    if center == 'white':
        # White center:
        # Low mag -> White (Saturation 0, Value 1)
        # High mag -> Full Color (Saturation saturation, Value value)

        S = saturation * norm_mag
        V = 1 + (value - 1) * norm_mag

    elif center == 'black':
        # Black center:
        # Low mag -> Black (Value 0)
        # High mag -> Full Color (Saturation saturation, Value value)

        S = saturation * np.ones_like(norm_mag)
        V = value * norm_mag

    else:
        raise ValueError(f"Unknown center '{center}'. Use 'white' or 'black'.")

    hsv = np.stack([H, S, V], axis=-1)
    rgb = mcolors.hsv_to_rgb(hsv)

    return rgb
