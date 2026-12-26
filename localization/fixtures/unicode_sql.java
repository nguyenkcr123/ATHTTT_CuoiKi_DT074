class Demo {
 void doPost(Request request, Response response) throws Exception {
  // Dữ liệu: tiếng Việt
  String x=request.getParameter("x");
  stmt.executeQuery(x);
 }
}
