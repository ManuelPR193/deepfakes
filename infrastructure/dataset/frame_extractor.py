import cv2
import os


class FrameExtractor:

    def extract_frames(
            self,
            video_path,
            output_folder="frames"):

        os.makedirs(output_folder, exist_ok=True)

        cap = cv2.VideoCapture(video_path)

        count = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            if count % 30 == 0:

                filename = os.path.join(
                    output_folder,
                    f"frame_{count}.jpg"
                )

                cv2.imwrite(filename, frame)

            count += 1

        cap.release()