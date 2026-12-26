class Demo {
 void doPost(Request request, Response response) throws Exception {
  String x=request.getParameter("x");
  PreparedStatement p=conn.prepareStatement("select * from t where x=?");
  p.setString(1,x);
  p.executeQuery();
 }
}
