import cv2
import numpy as np

def preprocess_image(img_path: str, target_size=(256, 256)):
    """
    Preprocesses an image for the MobileViT model.
    Steps: Resize, White Balance (Scale to mean 128), Clip, and Convert to RGB.
    """
    # 1. Read and Resize
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Could not read image at {img_path}")
        
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_CUBIC)
    img = img.astype(np.float32)
    
    # 2. Split BGR channels
    b, g, r = cv2.split(img)
    
    # 3. Calculate means and scaling factors
    b_mean = cv2.mean(b)[0]
    g_mean = cv2.mean(g)[0]
    r_mean = cv2.mean(r)[0]
    
    scale_r = 128.0 / r_mean if r_mean != 0 else 1.0
    scale_g = 128.0 / g_mean if g_mean != 0 else 1.0
    scale_b = 128.0 / b_mean if b_mean != 0 else 1.0
    
    # 4. Scale and Clip
    r = np.clip(cv2.multiply(r, scale_r), 0, 255)
    g = np.clip(cv2.multiply(g, scale_g), 0, 255)
    b = np.clip(cv2.multiply(b, scale_b), 0, 255)
    
    # 5. Maintain precision (round to 1 decimal place as per original requirement)
    r = np.round(r, 1)
    g = np.round(g, 1)
    b = np.round(b, 1)
    
    # 6. Merge and convert to uint8 then RGB
    merged = cv2.merge([b, g, r])
    img_uint8 = cv2.convertScaleAbs(merged)
    final_img = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2RGB)
    
    return final_img

if __name__ == "__main__":
    # Example usage
    # processed = preprocess_image("test.jpg")
    pass
