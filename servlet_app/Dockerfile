# Base Tomcat image with Java 17
FROM tomcat:10.1-jdk17

# Set working directory
WORKDIR /usr/local/tomcat

# Optional: remove default webapps
RUN rm -rf webapps/ROOT

# Copy your built WAR file into Tomcat
COPY target/ShapServletProject.war /usr/local/tomcat/webapps/ShapServletProject.war

# Expose Tomcat port
EXPOSE 8080

# Start Tomcat
CMD ["catalina.sh", "run"]
