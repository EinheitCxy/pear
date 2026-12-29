FROM scratch
ADD base.tar.gz /
COPY ros.gpg /usr/share/keyrings/ros.gpg
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 ROS_DISTRO=lyrical
RUN printf 'Types: deb\nURIs: http://mirrors.tuna.tsinghua.edu.cn/ubuntu\nSuites: resolute resolute-updates\nComponents: main universe\nSigned-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg\n' > /etc/apt/sources.list.d/ubuntu.sources && \
    echo 'deb [signed-by=/usr/share/keyrings/ros.gpg] http://mirrors.tuna.tsinghua.edu.cn/ros2/ubuntu resolute main' > /etc/apt/sources.list.d/ros.list && \
    apt-get -o Acquire::Retries=3 -o APT::Update::Error-Mode=any update
RUN apt-get install -y --no-install-recommends -o Acquire::Retries=3 python3-yaml ros-lyrical-rclpy ros-lyrical-rmw-fastrtps-cpp ros-lyrical-tf2-ros-py ros-lyrical-nav2-lifecycle-manager ros-lyrical-nav2-map-server ros-lyrical-nav2-planner ros-lyrical-nav2-navfn-planner ros-lyrical-nav2-controller ros-lyrical-nav2-mppi-controller ros-lyrical-nav2-velocity-smoother ros-lyrical-nav2-bt-navigator && apt-get clean
