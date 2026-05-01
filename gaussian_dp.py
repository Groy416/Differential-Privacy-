import numpy as np
import cv2
import librosa
import tensorflow as tf

# Function to add Gaussian noise
def add_gaussian_noise(data, noise_multiplier):
    noise = np.random.normal(0, noise_multiplier, data.shape)
    return data + noise

# Process Image
def process_image(image_path, noise_multiplier):
    image = cv2.imread(image_path)
    noisy_image = add_gaussian_noise(image, noise_multiplier)
    return noisy_image

# Process Text
def process_text(text_embeddings, noise_multiplier):
    noisy_embeddings = add_gaussian_noise(text_embeddings.numpy(), noise_multiplier)
    return tf.convert_to_tensor(noisy_embeddings)

# Process Audio
def process_audio(audio_path, noise_multiplier):
    audio, sr = librosa.load(audio_path)
    noisy_audio = add_gaussian_noise(audio, noise_multiplier)
    return noisy_audio

# Process Video
def process_video(video_path, noise_multiplier):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        noisy_frame = add_gaussian_noise(frame, noise_multiplier)
        frames.append(noisy_frame)
    
    cap.release()
    return np.array(frames)

# Main function to run the processing
def main():
    noise_multiplier = 25  # Adjust this value for privacy level

    # Input dataset paths
    image_path =  'C:\\Users\\User\\Desktop\\IMG-20240130-WA0226.jpg'  # Use raw string  # Replace with your image path
    text_embeddings = tf.random.uniform((10, 300))  # Example text embeddings
    audio_path = 'C:\\Users\\User\\Desktop\\601audio1.wav'  # Replace with your audio path
    video_path = 'C:\\Users\\User\\Desktop\\20230311_124703.mp4'  # Replace with your video path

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