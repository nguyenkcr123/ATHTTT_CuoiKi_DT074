import jakarta.servlet.http.HttpServletRequest;
import java.sql.*;

public class SqlExample {
    public void search(HttpServletRequest request, Connection connection) throws Exception {
        String user = request.getParameter("user");
        String query = "SELECT id FROM users WHERE name = '" + user + "'";
        try (Statement statement = connection.createStatement()) {
            statement.executeQuery(query);
        }
    }
}
