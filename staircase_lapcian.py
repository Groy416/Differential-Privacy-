import numpy as np
import cv2
import librosa
import tensorflow as tf

# Function Staircase Laplacian noise
def add_discrete_staircase_laplacian_noise(data, noise_multiplier, step_size=1):
    # Generate Laplacian noise
    laplacian_noise = np.random.laplace(0, noise_multiplier, data.shape)
    # Create discrete staircase effect by rounding the noise to the nearest step size (Using np.round in the context of adding discrete staircase Laplacian noise serves a specific purpose: it helps to create a discrete representation of the noise that is added to the data. )
    staircase_noise = np.round(laplacian_noise / step_size) * step_size
    
    return data + staircase_noise

# Process Image
def process_image(image_path, noise_multiplier, step_size=1):
    image = cv2.imread(image_path)
    noisy_image = add_discrete_staircase_laplacian_noise(image.astype(np.float32), noise_multiplier, step_size)
    return np.clip(noisy_image, 0, 255).astype(np.uint8)  # Clip to valid range

# Process Text
def process_text(text_embeddings, noise_multiplier, step_size=1):
    noisy_embeddings = add_discrete_staircase_laplacian_noise(text_embeddings.numpy(), noise_multiplier, step_size)
    return tf.convert_to_tensor(noisy_embeddings)

# Process Audio
def process_audio(audio_path, noise_multiplier, step_size=1):
    audio, sr = librosa.load(audio_path)
    noisy_audio = add_discrete_staircase_laplacian_noise(audio, noise_multiplier, step_size)
    return noisy_audio

# Process Video
def process_video(video_path, noise_multiplier, step_size=1):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        noisy_frame = add_discrete_staircase_laplacian_noise(frame.astype(np.float32), noise_multiplier, step_size)
        frames.append(np.clip(noisy_frame, 0, 255).astype(np.uint8))  # Clip to valid range
    
    cap.release()
    return np.array(frames)

# Main function to run the processing
def main():
    noise_multiplier = 1.0  # privacy level
    step_size = 1  # granularity of the noise

    # Input dataset paths
    image_path = r'C:\Users\User\Desktop\IMG-20240130-WA0226.jpg'  # image path
    text_embeddings = tf.random.uniform((10, 300))  # text embeddings
    audio_path = r'C:\Users\User\Desktop\601audio1.wav'  #audio path
    video_path = r'C:\Users\User\Desktop\20230311_124703.mp4'  # video path

    # Process each data type
    noisy_image = process_image(image_path, noise_multiplier, step_size)
    noisy_text = process_text(text_embeddings, noise_multiplier, step_size)
    noisy_audio = process_audio(audio_path, noise_multiplier, step_size)
    noisy_video = process_video(video_path, noise_multiplier, step_size)

    # Output results (for demonstration purposes)
    cv2.imwrite('noisy_image.jpg', noisy_image)
    print("Noisy text embeddings:", noisy_text)
    librosa.output.write_wav('noisy_audio.wav', noisy_audio, sr=22050)
    print("Processed video frames count:", len(noisy_video))

if __name__ == "__main__":
    main()