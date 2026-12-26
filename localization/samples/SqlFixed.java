import javax.servlet.http.HttpServletRequest;
import java.sql.Connection;
import java.sql.PreparedStatement;

public class SqlFixed {
    public void lookup(HttpServletRequest request, Connection connection) throws Exception {
        String user = request.getParameter("user");
        PreparedStatement statement = connection.prepareStatement("SELECT * FROM users WHERE name = ?");
        statement.setString(1, user);
        statement.executeQuery();
    }
}
