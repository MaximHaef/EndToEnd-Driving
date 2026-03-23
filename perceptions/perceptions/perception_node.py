#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
import cv2
import csv
import random
import os
from interfaces.msg import VehicleControlCmd

save_dir = "data5"
init_steering = 0.0
beta = 1.0
starting_img_id = 0


class DataCollectionNode(Node):
    def __init__(self):
        super().__init__('data_collection_node')
        
        # Ensure the data directory exists
        os.makedirs(f"{save_dir}/images", exist_ok=True)
        
        # Storage for latest messages
        self.img_msg = None
        self.rc_msg = None
        
        # Create subscribers for multiple topics
        self.camera_sub = self.create_subscription(
            Image, 
            'sensors/camera', 
            self.image_callback,
            10
        )
        self.rc_sub = self.create_subscription(
            VehicleControlCmd, 
            'vehicle_control_cmd/teleops', 
            self.rc_callback,
            10
        )
        
        # Timer for processing at fixed rate
        self.update_rate = 10.0  # Hz
        self.timer = self.create_timer(1.0 / self.update_rate, self.process_callback)
        
        # CSV file setup
        self.f = open(f"{save_dir}/labels.csv", "w", newline="")
        self.writer = csv.writer(self.f)
        self.writer.writerow(["filename", "steering", "prev_steering"])
        
        # DAgger parameters
        self.beta = beta
        self.img_id = starting_img_id
        self.save_dir = save_dir
        self.expert_prev = init_steering
        self.learned_policy = None
        self.pressed_prev = False
        self.started = False
        self.recording = False  # Changed: Start with recording disabled
        
        # CV Bridge for converting ROS images to OpenCV
        self.bridge = CvBridge()
        
        self.get_logger().info('Data collection node initialized. Press emergency stop to start recording.')
    
    def image_callback(self, msg):
        """Callback for camera images - just stores the latest message"""
        self.img_msg = msg
        self.get_logger().debug('Image received')
    
    def rc_callback(self, msg):
        """Callback for RC commands - just stores the latest message"""
        self.rc_msg = msg
        self.get_logger().debug('RC command received')
    
    def process_callback(self):
        """
        This callback is triggered at 10 Hz.
        Processes the latest synchronized data.
        """
        # Check if we have both messages
        if self.img_msg is None or self.rc_msg is None:
            self.get_logger().warn('Waiting for both image and RC data...')
            return
        
        # Check emergency stop button state
        emergency_stop = self.rc_msg.emergency_stop
        speed = self.rc_msg.speed
        
        # Toggle recording on button press (rising edge detection)
        if emergency_stop and not self.started:
            self.recording = True
            self.started = True
            self.get_logger().info('Recording STARTED')

        if emergency_stop and self.started:
            self.recording = False
            self.get_logger().info('Recording STOPPED')
        elif not emergency_stop and self.started:
            self.recording = True
        self.pressed_prev = emergency_stop
        
        # If not recording, skip data collection
        if not self.recording:
            return
        
        self.get_logger().info('Processing Input Data:')
        self.get_logger().info(f'Speed: {speed}')
        
        # Convert ROS Image message to OpenCV format
        try:
            img_raw = self.bridge.imgmsg_to_cv2(self.img_msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Failed to convert image: {e}')
            return
        
        height, width = img_raw.shape[:2]
        steering_angle = self.rc_msg.steering_angle
        
        self.get_logger().info(f'  Image: {width}x{height}')
        self.get_logger().info(f'  Steering: {steering_angle:.3f}')
        
        # TODO: Crop image to only contain road
        processed_img = img_raw  # Placeholder for processed image
        pr_height, pr_width = processed_img.shape[:2]
        self.get_logger().info(f'  Processed Image: {pr_width}x{pr_height}')
        
        # Collect data
        self.collect_data(processed_img, steering_angle)
        self.get_logger().info(f'  Collected data for image ID: {self.img_id - 1}')

    def collect_data(self, img: np.ndarray, expert: float):
        """
        For each timestep, the image and expert control is recorded. 
        The next action is then chosen by dagger_policy.
        Additionally, the previous control is recorded to leave the option 
        of also conditioning the network on it.
        """
        filename = f"{self.img_id:06d}.jpg"
        self.get_logger().info('Saving Image')
        cv2.imwrite(f"{self.save_dir}/images/{filename}", img)
        self.writer.writerow([filename, expert, self.expert_prev])

        if self.learned_policy is None:
            learned_steering = 0.0
        else:
            learned_steering = self.learned_policy(img)

        self.expert_prev = expert
        self.img_id = self.img_id + 1
        return self.dagger_policy(expert, learned_steering)
    
    def dagger_policy(self, expert: float, learned: float) -> float:
        """
        Depending on beta, DAgger randomly selects either the expert or 
        the learned policy to perform the next command during data collection. 
        This exposes the agent to disadvantageous states and teaches recovery 
        to the expert trajectory to combat the distributional shift.
        """
        a = random.uniform(0, 1)
        if a < self.beta:
            return expert
        else:
            return learned


def main(args=None):
    print('Starting data collection node...')
    rclpy.init(args=args)
    node = DataCollectionNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.f.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()