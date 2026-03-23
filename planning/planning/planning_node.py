import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
from interfaces.msg import VehicleControlCmd
import cv2
from planning.cnn_model import CNNcar, load_model, apply_transforms
import torch
import random

class PlanningNode(Node):
    def __init__(self):
        super().__init__('planning_node')
        self.beta = self.get_parameter('beta').value
        self.model_filename = self.get_parameter('model_filename').value
        model_path = f"../model/{self.model_filename}"
        self.bridge = CvBridge()
        self.subscription = self.create_subscription(
            Image,
            'sensors/camera',
            self.image_callback,
            10)
        self.subscription  # prevent unused variable warning
        self.rc_sub = self.create_subscription(
            VehicleControlCmd,
            'vehicle_control_cmd/teleops',
            self.rc_callback,
            10
        )
        self.control_pub = self.create_publisher(VehicleControlCmd, 'vehicle_control_cmd/planner', 10)
        self.img = None
        self.rc_msg = None
        self.update_rate = 10.0  # Hz
        self.timer = self.create_timer(1.0 / self.update_rate, self.process_callback)
        # self.model, self.device = load_model(model_path=model_path)
        self.get_logger().info('Model loaded successfully.')

    def image_callback(self, msg):
        # Convert ROS Image message to OpenCV image
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        cv_image_gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        self.img = cv_image_gray

    def rc_callback(self, msg):
        """Callback for RC commands - just stores the latest message"""
        self.rc_msg = msg
        self.get_logger().debug('RC command received')

    def process_callback(self):
        # Check if we have received RC messages
        if self.rc_msg is None:
            self.get_logger().warn('Waiting for RC messages...', throttle_duration_sec=2.0)
            return
        
        # Check if we have received image data
        if self.img is None:
            self.get_logger().warn('Waiting for camera images...', throttle_duration_sec=2.0)
            return

        control_msg = VehicleControlCmd()
        control_msg.speed = 0.3
        control_msg.emergency = self.rc_msg.emergency_stop

        a = random.uniform(0, 1)
        if a <= self.beta:
            origin = "expert"
            control_msg.steering = self.rc_msg.steering
        else:
            origin = "learned"
            # with torch.no_grad():
            #     output = self.model(apply_transforms(self.img))
            #     learned = output[0, 0].item()
            control_msg.steering = 0.3  # learned
        
        self.control_pub.publish(control_msg)
        self.get_logger().info(f'Published {origin} steering angle: {control_msg.steering}')

def main(args=None):
    beta = 1
    model_filename = "best_model.pth"
    model_path = f"../model/{model_filename}"
    rclpy.init(args=args)
    node = PlanningNode(model_path=model_path, beta=beta)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()