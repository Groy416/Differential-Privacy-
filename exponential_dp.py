import numpy as np
import cv2
import librosa
import tensorflow as tf

# Function to add Exponential noise
def add_exponential_noise(data, noise_multiplier):
    # Generate Exponential noise
    noise = np.random.exponential(scale=noise_multiplier, size=data.shape)
    return data + noise

# Process Image
def process_image(image_path, noise_multiplier):
    image = cv2.imread(image_path)
    noisy_image = add_exponential_noise(image.astype(np.float32), noise_multiplier)
    return np.clip(noisy_image, 0, 255).astype(np.uint8)  # Clip to valid range

# Process Text
def process_text(text_embeddings, noise_multiplier):
    noisy_embeddings = add_exponential_noise(text_embeddings.numpy(), noise_multiplier)
    return tf.convert_to_tensor(noisy_embeddings)

# Process Audio
def process_audio(audio_path, noise_multiplier):
    audio, sr = librosa.load(audio_path)
    noisy_audio = add_exponential_noise(audio, noise_multiplier)
    return noisy_audio

# Process Video
def process_video(video_path, noise_multiplier):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        noisy_frame = add_exponential_noise(frame.astype(np.float32), noise_multiplier)
        frames.append(np.clip(noisy_frame, 0, 255).astype(np.uint8))  # Clip to valid range
    
    cap.release()
    return np.array(frames)

# Main function to run the processing
def main():
    noise_multiplier = 1.0  # Adjust this value for privacy level

    # Input dataset paths
    image_path = r'C:\Users\User\Desktop\IMG-20240130-WA0226.jpg'  # Replace with your image path
    text_embeddings = tf.random.uniform((10, 300))  # Example text embeddings
    audio_path = r'C:\Users\User\Desktop\601audio1.wav'  # Replace with your audio path
    video_path = r'C:\Users\User\Desktop\20230311_124703.mp4'  # Replace with your video path

    # Process each data type
    noisy_image = process_image(image_path, noise_multiplier)
    noisy_text = process_text(text_embeddings, noise_multiplier)
    noisy_audio = process_audio(audio_path, noise_multiplier)
    noisy_video = process_video(video_path, noise_multiplier)

    # Output results (for demonstration purposes)
    cv2.imwrite('noisy_image.jpg', noisy_image)
    print("Noisy text embeddings:", noisy_text)
    librosa.output.write_wav('noisy_audio.wav', noisy_audio, sr=22050)
    print("Processed video frames count:", len(noisy_video))

if __name__ == "__main__":
    main()